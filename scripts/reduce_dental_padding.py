"""Build reversible, experimental views that reduce likely padded rotations."""

import argparse
import hashlib
import io
import json
import os
import tempfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from aidl_ml.datasets.manifest import ImageStore
from aidl_ml.detection.review import iou
from audit_dental_augmentation_filter import draw_chart
from audit_dental_dataset_health import OUTPUT as HEALTH, ROOT
from audit_dental_pixel_quality import jsonl, write_json
from audit_padded_photo_links import SIZE, dhash, orient
from build_dental_registry import project_boxes, verified_transform
from match_dental_photo_families import file_hash
from merge_dental_candidates import write_lines

FLAGS = {"rotated_white", "rotated_black"}
OUTPUT = Path("data/splits/dental_padding_reduction_v1")
RESULTS = Path("ml/results/dental_padding_reduction_v1")


def rectified(raw, kind):
    """Return a preview and the normalized original-to-preview transform."""
    with Image.open(io.BytesIO(raw)) as image:
        if image.getexif().get(274, 1) != 1:
            return None
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None:
        return None
    if not kind:
        return cv2.cvtColor(cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY), np.eye(3)
    h, w = bgr.shape[:2]
    scale = min(1., SIZE / max(h, w))
    bgr = cv2.resize(bgr, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    h, w = bgr.shape[:2]
    lo, hi = bgr.min(axis=2), bgr.max(axis=2)
    mask = (lo >= 238) & ((hi - lo) <= 15) if kind == "white" else hi <= 16
    content = cv2.morphologyEx((~mask).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(content, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    rect = cv2.minAreaRect(max(contours, key=cv2.contourArea))
    if min(rect[1]) < 5:
        return None
    points = cv2.boxPoints(rect)
    points = np.roll(points, -int(np.argmin(points.sum(axis=1))), axis=0).astype(np.float32)
    dest = np.float32([[0, 0], [SIZE - 1, 0], [SIZE - 1, SIZE - 1], [0, SIZE - 1]])
    warp = cv2.getPerspectiveTransform(points, dest)
    norm = np.diag([1 / (SIZE - 1), 1 / (SIZE - 1), 1.]) @ warp @ np.diag([w - 1, h - 1, 1.])
    return cv2.cvtColor(cv2.warpPerspective(bgr, warp, (SIZE, SIZE)), cv2.COLOR_BGR2GRAY), norm


def orientation_matrix(code):
    rotation = np.array([[0., 1., 0.], [-1., 0., 1.], [0., 0., 1.]])
    flip = np.array([[-1., 0., 1.], [0., 1., 0.], [0., 0., 1.]])
    return (flip if code >= 4 else np.eye(3)) @ np.linalg.matrix_power(rotation, code % 4)


def covered_boxes(projected, reference, minimum_iou=.5):
    """Require a distinct same-class reference box for every projected box."""
    edges = [[j for j, b in enumerate(reference)
              if a["target"] == b["target"] and iou(a["box"], b["box"]) >= minimum_iou]
             for a in projected]
    assigned = {}

    def assign(i, visited):
        for j in edges[i]:
            if j in visited:
                continue
            visited.add(j)
            if j not in assigned or assign(assigned[j], visited):
                assigned[j] = i
                return True
        return False

    return all(assign(i, set()) for i in range(len(projected)))


def counts(rows):
    return {"records": len(rows), "groups": len({r["split_group_id"] for r in rows}),
            "classes": dict(Counter(c for _, c in {(r["split_group_id"], a["target"])
                        for r in rows for a in r["annotations"]})),
            "splits": dict(Counter(r["split"] for r in rows))}


def build(root, health, output, results):
    parent = json.loads((root / "run.json").read_text(encoding="utf8"))
    audit = json.loads((health / "run.json").read_text(encoding="utf8"))
    if audit["parent_run_sha256"] != file_hash(root / "run.json"):
        raise ValueError("Health audit belongs to another split")
    for base, hashes in ((root, parent["outputs"]), (health, audit["outputs"])):
        for name, digest in hashes.items():
            if file_hash(base / name) != digest:
                raise ValueError(f"Checksum mismatch: {base / name}")
    if output.exists() or results.exists():
        raise FileExistsError("Output or results already exists")
    rows = sorted((r for s in ("train", "valid", "test") for r in jsonl(root / f"{s}.jsonl")),
                  key=lambda r: r["image_id"])
    metrics = {r["image_id"]: r for r in jsonl(health / "metrics.jsonl")}
    if len({r["image_id"] for r in rows}) != len(rows) or set(metrics) != {r["image_id"] for r in rows}:
        raise ValueError("Image IDs differ")
    kinds = {i: ("white" if "rotated_white" in m["flags"] else "black" if "rotated_black" in m["flags"] else None)
             for i, m in metrics.items()}
    groups = defaultdict(list)
    for row in rows:
        groups[row["split_group_id"]].append(row)
    if any(len({r["split"] for r in group}) != 1 for group in groups.values()):
        raise ValueError("Parent has a cross-split group")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    matches = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=output.name + ".building-", dir=output.parent) as tmp, ExitStack() as stack:
        stage = Path(tmp) / "views"
        stage.mkdir()
        stores = {}

        @lru_cache(maxsize=256)
        def preview(path, member, digest, kind):
            if path not in stores:
                stores[path] = stack.enter_context(ImageStore(Path(path)))
            with stores[path].open(member) as stream:
                raw = stream.read()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError("Source image hash mismatch")
            return rectified(raw, kind)

        def get(row):
            ref = row["image_ref"]
            return preview(ref["path"], ref["member"], row["sha256"], kinds[row["image_id"]])

        def match(a, b):
            pa, pb = get(a), get(b)
            if pa is None or pb is None:
                return None
            ga, ta = pa
            gb, tb = pb
            ranks = sorted(range(8), key=lambda o: (int(dhash(ga) ^ dhash(orient(gb, o))).bit_count(), o))
            ok, encoded = cv2.imencode(".png", ga)
            if not ok:
                return None
            for orientation in ranks[:2]:
                ok, target = cv2.imencode(".png", orient(gb, orientation))
                fitted = verified_transform(encoded.tobytes(), target.tobytes(), None) if ok else None
                if fitted is None:
                    continue
                transform = np.linalg.inv(orientation_matrix(orientation) @ tb) @ fitted[0] @ ta
                projected = project_boxes(a["annotations"], transform)
                if projected and covered_boxes(projected, b["annotations"]):
                    return {"clean_image_id": b["image_id"], "orientation": orientation,
                            "geometry": fitted[1], "matched_boxes": len(projected)}
            return None

        for group in groups.values():
            clean = [r for r in group if not kinds[r["image_id"]]]
            for padded in (r for r in group if kinds[r["image_id"]]):
                for sibling in sorted(clean, key=lambda r: (-len(r["annotations"]), r["image_id"])):
                    needed = Counter(a["target"] for a in padded["annotations"])
                    available = Counter(a["target"] for a in sibling["annotations"])
                    if needed - available:
                        continue
                    proof = match(padded, sibling)
                    if proof:
                        matches[padded["image_id"]] = proof
                        break

        summaries = {}
        for mode in ("strict", "family_preferred"):
            excluded = {i for i, kind in kinds.items() if kind and (mode == "strict" or i in matches)}
            kept = [r for r in rows if r["image_id"] not in excluded]
            view = stage / mode
            view.mkdir()
            for split in ("train", "valid", "test"):
                write_lines(view / f"{split}.jsonl", (r for r in kept if r["split"] == split))
            write_lines(view / "quality.jsonl", (r for r in jsonl(root / "quality.jsonl") if r["image_id"] not in excluded))
            write_lines(view / "excluded.jsonl", ({"record": r, "padding": kinds[r["image_id"]],
                        "clean_sibling_proof": matches.get(r["image_id"])} for r in rows if r["image_id"] in excluded))
            summary = {"before": counts(rows), "kept": counts(kept),
                       "excluded": counts([r for r in rows if r["image_id"] in excluded]),
                       "excluded_by_kind": dict(Counter(kinds[i] for i in excluded)),
                       "padded_retained": sum(bool(kinds[r["image_id"]]) for r in kept)}
            summaries[mode] = summary
            write_json(view / "summary.json", summary)
            write_json(view / "run.json", {"policy": f"experimental_padding_{mode}_v1",
                       "parent_run_sha256": file_hash(root / "run.json"), "health_run_sha256": file_hash(health / "run.json"),
                       "script_sha256": file_hash(Path(__file__)), "minimum_box_iou": .5,
                       "outputs": {p.name: file_hash(p) for p in sorted(view.iterdir())}})
        os.replace(stage, output)
    results.mkdir(parents=True)
    write_json(results / "summary.json", {"views": summaries, "padded_records_with_clean_proof": len(matches),
               "note": "Padding flags are heuristic. No source pixels or annotations were changed."})
    for mode, summary in summaries.items():
        draw_chart(results / f"{mode}_balance.png", summary)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--health", type=Path, default=HEALTH)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    print(json.dumps(build(args.root, args.health, args.output, args.results), indent=2))


if __name__ == "__main__":
    main()
