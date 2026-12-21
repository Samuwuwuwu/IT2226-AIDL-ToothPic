"""Measure color outliers using the existing grouped split and box-transfer matcher.

No image, annotation or family assignment is changed. Color statistics are
screening signals, and cannot establish that an image was augmented.
"""

import argparse
import hashlib
import io
import json
import os
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from aidl_ml.datasets.manifest import ImageStore
from audit_dental_pixel_quality import jsonl, write_json
from build_dental_registry import verified_transform
from match_dental_photo_families import file_hash
from merge_dental_candidates import write_lines
from regroup_merged_dental import grouping_link

ROOT = Path("data/splits/dental_family_candidate_grouped_v2")
LINKS = Path("data/audits/dental_merged_photo_links_v1/queries.jsonl")
AUDIT = Path("data/audits/dental_augmentation_screen_v3")
OUTPUT = Path("data/splits/dental_family_color_screened_v1")
RESULTS = Path("ml/results/dental_augmentation_filter_v1")

FOREST_FEATURES = (
    "mean_saturation", "sat_p90", "sat_p99", "high_saturation", "chroma_clipped",
    "red_low", "red_high", "green_low", "green_high", "blue_low", "blue_high",
    "red_std", "green_std", "blue_std", "range_p90", "warm_clipped", "cool_clipped",
)


def distribution(values):
    """Discrete percentiles from an 8-bit histogram."""
    hist = np.bincount(values.astype(np.uint8).ravel(), minlength=256)
    cumulative = np.cumsum(hist)
    return [float(np.searchsorted(cumulative, q * (values.size - 1) + 1))
            for q in (.01, .10, .50, .90, .99)]


def color_metrics(bgr, mask=None):
    pixels = bgr[mask] if mask is not None else bgr.reshape(-1, 3)
    if not len(pixels):
        raise ValueError("Empty color measurement")
    hsv = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    lo, hi = pixels.min(axis=1), pixels.max(axis=1)
    sat = hsv[:, 1]
    result = {"mean_saturation": float(sat.mean() / 255),
              "high_saturation": float(((sat >= 217) & (hsv[:, 2] >= 51)).mean()),
              "chroma_clipped": float(((hi >= 245) & (lo <= 10)).mean()),
              "white_clipped": float((lo >= 250).mean()),
              "black_clipped": float((hi <= 5).mean()),
              "warm_clipped": float(((pixels[:, 2] >= 245) & (pixels[:, 0] <= 10)).mean()),
              "cool_clipped": float(((pixels[:, 0] >= 245) & (pixels[:, 2] <= 10)).mean())}
    for name, channel in zip(("blue", "green", "red"), pixels.T, strict=True):
        result[name + "_mean"] = float(channel.mean())
        result[name + "_std"] = float(channel.std())
        result[name + "_low"] = float((channel <= 5).mean())
        result[name + "_high"] = float((channel >= 250).mean())
        for q, value in zip(("p01", "p10", "p50", "p90", "p99"), distribution(channel), strict=True):
            result[name + "_" + q] = value
    for q, value in zip(("p01", "p10", "p50", "p90", "p99"), distribution(sat), strict=True):
        result["sat_" + q] = value / 255
    for q, value in zip(("p01", "p10", "p50", "p90", "p99"), distribution(hi - lo), strict=True):
        result["range_" + q] = value
    return result


def preview(raw):
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError("Unreadable image")
    h, w = image.shape[:2]
    scale = min(1., 512 / max(h, w))
    small = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=cv2.INTER_AREA)
    return color_metrics(small)


def square(raw, size=384):
    with Image.open(io.BytesIO(raw)) as image:
        return np.asarray(image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS))[:, :, ::-1].copy()


def aligned_colors(raw_a, raw_b):
    """Use the same conservative transform used to transfer source boxes."""
    for orientation in (None, Image.Transpose.FLIP_LEFT_RIGHT):
        fitted = verified_transform(raw_a, raw_b, orientation)
        if fitted is None:
            continue
        transform, proof = fitted
        a, b = square(raw_a), square(raw_b)
        size = b.shape[0]
        scale = np.diag([size - 1., size - 1., 1.])
        pixels = scale @ transform @ np.linalg.inv(scale)
        warped = cv2.warpPerspective(a, pixels, (size, size))
        mask = cv2.warpPerspective(np.ones((size, size), np.uint8), pixels, (size, size))
        valid = cv2.erode(mask, np.ones((5, 5), np.uint8)).astype(bool)
        if not valid.any():
            continue
        return {"flipped": orientation is not None, **proof, "overlap": float(valid.mean()),
                "color_a": color_metrics(warped, valid), "color_b": color_metrics(b, valid)}
    return None


def measure(root, links, output, workers):
    if output.exists():
        raise FileExistsError(output)
    parent = json.loads((root / "run.json").read_text(encoding="utf8"))
    for name, digest in parent["outputs"].items():
        if file_hash(root / name) != digest:
            raise ValueError(f"Parent checksum mismatch: {name}")
    link_run = json.loads((links.parent / "run.json").read_text(encoding="utf8"))
    if parent["audit_sha256"] != file_hash(links) or link_run["quality_sha256"] != parent["parent_quality_sha256"]:
        raise ValueError("Photo links do not belong to the grouped view")
    rows = [r for s in ("train", "valid", "test") for r in jsonl(root / f"{s}.jsonl")]
    by_id = {r["image_id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate image ID")
    pairs = defaultdict(list)
    for result in jsonl(links):
        for pair in result["pairs"]:
            if not grouping_link(pair):
                continue
            a, b = pair["query"], pair["reference"]
            if by_id[a]["split_group_id"] != by_id[b]["split_group_id"]:
                raise ValueError("Verified link crosses the existing group")
            pairs[by_id[a]["split_group_id"]].append((a, b))
    groups = defaultdict(list)
    for row in rows:
        groups[row["split_group_id"]].append(row)
    cv2.setNumThreads(1)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=output.name + ".building-", dir=output.parent) as tmp:
        stage = Path(tmp) / "audit"
        stage.mkdir()
        with ExitStack() as stack:
            stores = {p: stack.enter_context(ImageStore(Path(p))) for p in sorted({r["image_ref"]["path"] for r in rows})}

            def process(group_id):
                records, raw_images = [], {}
                for row in sorted(groups[group_id], key=lambda r: r["image_id"]):
                    ref = row["image_ref"]
                    with stores[ref["path"]].open(ref["member"]) as stream:
                        raw = stream.read()
                    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                        raise ValueError("Source image hash mismatch")
                    ident = row["image_id"]
                    records.append({"image_id": ident, "group": group_id, "source": row["primary_source"],
                                    "metrics": preview(raw)})
                    if group_id in pairs:
                        raw_images[ident] = raw
                proofs = []
                for a, b in pairs.get(group_id, []):
                    cv2.setRNGSeed(42)
                    proof = aligned_colors(raw_images[a], raw_images[b])
                    if proof:
                        proofs.append({"a": a, "b": b, **proof})
                return records, proofs

            records, proofs = [], []
            with ThreadPoolExecutor(workers) as pool:
                for i, (r, p) in enumerate(pool.map(process, sorted(groups)), 1):
                    records.extend(r)
                    proofs.extend(p)
                    if i % 1000 == 0:
                        print(f"Measured {i}/{len(groups)} groups", flush=True)
        write_lines(stage / "metrics.jsonl", records)
        write_lines(stage / "aligned_pairs.jsonl", proofs)
        write_json(stage / "run.json", {"parent_run_sha256": file_hash(root / "run.json"),
                   "links_sha256": file_hash(links), "script_sha256": file_hash(Path(__file__)),
                   "transfer_script_sha256": file_hash(Path(__file__).with_name("build_dental_registry.py")),
                   "opencv": cv2.__version__, "candidate_links": sum(map(len, pairs.values())),
                   "outputs": {p.name: file_hash(p) for p in sorted(stage.iterdir())}})
        os.replace(stage, output)
    return {"records": len(records), "aligned_pairs": len(proofs), "candidate_links": sum(map(len, pairs.values()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure",))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--links", type=Path, default=LINKS)
    parser.add_argument("--audit", type=Path, default=AUDIT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    print(json.dumps(measure(args.root, args.links, args.audit, args.workers), indent=2))


if __name__ == "__main__":
    main()
