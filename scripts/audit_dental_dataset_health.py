"""Audit media, padding and annotation geometry in the screened candidate view.

This is a read-only audit. Flags are review signals and never remove records.
"""

import argparse
import hashlib
import html
import json
import os
import tempfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from aidl_ml.datasets.manifest import ImageStore
from aidl_ml.detection.review import iou
from audit_dental_pixel_quality import font, jsonl, write_json
from match_dental_photo_families import file_hash
from merge_dental_candidates import write_lines

ROOT = Path("data/splits/dental_family_color_screened_v1")
QWEN = Path("data/audits/dental_qwen_families_v1/qwen.jsonl")
OUTPUT = Path("data/audits/dental_dataset_health_v1")
RESULTS = Path("ml/results/dental_dataset_health_v1")
FOCAL = {"caries", "calculus", "mouth_ulcer", "plaque"}


def padding(mask):
    """Find a tilted rectangular image surrounded by a neutral border."""
    h, w = mask.shape
    content = (~mask).astype(np.uint8)
    content = cv2.morphologyEx(content, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(content, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = {"fraction": float(mask.mean()), "angle": 0., "outside": 0., "outside_purity": 0.,
              "rect_fill": 0., "rotated": False, "axis_sides": 0}
    for line in (mask.mean(axis=1), mask.mean(axis=1)[::-1], mask.mean(axis=0), mask.mean(axis=0)[::-1]):
        thickness = 0
        for v in line:
            if v < .97:
                break
            thickness += 1
        result["axis_sides"] += thickness >= max(3, round(len(line) * .03))
    if not contours:
        return result
    contour = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(contour)
    rw, rh = rect[1]
    if min(rw, rh) < 5:
        return result
    angle = abs((rect[2] + 45) % 90 - 45)
    polygon = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(polygon, np.rint(cv2.boxPoints(rect)).astype(np.int32), 1)
    outside = polygon == 0
    outside_fraction = float(outside.mean())
    purity = float(mask[outside].mean()) if outside.any() else 0.
    fill = min(1., cv2.contourArea(cv2.convexHull(contour)) / (rw * rh))
    result.update(angle=float(angle), outside=outside_fraction, outside_purity=purity, rect_fill=float(fill))
    result["rotated"] = bool(angle >= 4 and outside_fraction >= .06 and purity >= .80 and fill >= .85)
    return result


def image_metrics(raw):
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError("Cannot decode image")
    h, w = image.shape[:2]
    scale = min(1., 384 / max(h, w))
    image = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lo, hi = image.min(axis=2), image.max(axis=2)
    white = (lo >= 238) & ((hi - lo) <= 15)
    black = hi <= 16
    height, width = gray.shape
    center = gray[height // 10: max(height // 10 + 1, height - height // 10),
                  width // 10: max(width // 10 + 1, width - width // 10)]
    patches = [p for row in np.array_split(gray, 4, axis=0) for p in np.array_split(row, 4, axis=1) if p.size]
    return {"center_std": float(center.std()), "patch_std_median": float(np.median([p.std() for p in patches])),
            "white_padding": padding(white), "black_padding": padding(black)}


def intersection_fraction(a, b):
    overlap = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    return overlap / max(1e-12, (a[2] - a[0]) * (a[3] - a[1]))


def box_metrics(row):
    anns = row["annotations"]
    flags = Counter()
    for a in anns:
        x1, y1, x2, y2 = a["box"]
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            flags["invalid"] += 1
            continue
        area = (x2 - x1) * (y2 - y1)
        if area < .0005:
            flags["tiny"] += 1
        if area > .90:
            flags["near_full_frame"] += 1
        if a["target"] in FOCAL and area > .45:
            flags["large_focal"] += 1
        for other in a.get("related_evidence", []):
            if other.get("target") == a["target"] and "box" in other:
                if iou(a["box"], other["box"]) < .25:
                    flags["related_low_iou"] += 1
    for i, a in enumerate(anns):
        for b in anns[i + 1:]:
            overlap = iou(a["box"], b["box"])
            if a["target"] == b["target"] and overlap >= .90:
                flags["same_class_duplicate"] += 1
            if a["target"] != b["target"] and overlap >= .85 and a["source"] != b["source"]:
                flags["cross_class_overlap"] += 1
    return flags


def health_flags(row, spatial, qwen):
    m = row["metrics"]
    flags = []
    if m["gray_std"] <= 8 or (spatial["center_std"] <= 8 and spatial["patch_std_median"] <= 4):
        flags.append("near_uniform")
    if spatial["white_padding"]["rotated"]:
        flags.append("rotated_white")
    if spatial["black_padding"]["rotated"]:
        flags.append("rotated_black")
    if spatial["white_padding"]["axis_sides"] >= 2:
        flags.append("white_border")
    if m["white_fraction"] >= .5 or m["dark_fraction"] >= .5:
        flags.append("extreme_exposure")
    if m["sharpness_laplacian"] <= 5:
        flags.append("low_sharpness")
    if m["min_side"] < 96:
        flags.append("small_image")
    boxes = box_metrics(row)
    if any(boxes[k] for k in ("cross_class_overlap", "same_class_duplicate", "related_low_iou", "invalid")):
        flags.append("box_disagreement")
    if boxes["large_focal"] or boxes["near_full_frame"]:
        flags.append("large_box")
    issues = qwen.get("prediction", {}).get("issues", []) if qwen else []
    if set(issues) & {"illustration", "render", "collage", "screenshot", "no_oral_region", "text_overlay", "watermark"}:
        flags.append("qwen_media")
    return flags, dict(boxes)


def choose_samples(rows, evidence, seed=42, count=16):
    categories = ("near_uniform", "rotated_white", "rotated_black", "white_border", "extreme_exposure",
                  "low_sharpness", "small_image", "box_disagreement", "large_box", "qwen_media", "random")
    rank = lambda category, ident: hashlib.sha256(f"{seed}:{category}:{ident}".encode()).digest()
    chosen, groups, samples = set(), set(), []
    for category in categories:
        pool = [r for r in rows if category == "random" or category in evidence[r["image_id"]]["flags"]]
        pool.sort(key=lambda r: rank(category, r["image_id"]))
        for r in pool:
            ident, group = r["image_id"], r["split_group_id"]
            if ident in chosen or group in groups:
                continue
            samples.append({"image_id": ident, "category": category})
            chosen.add(ident)
            groups.add(group)
            if sum(x["category"] == category for x in samples) >= count:
                break
    return samples


def sheets(root_rows, samples, output):
    output.mkdir()
    by_id = {r["image_id"]: r for r in root_rows}
    with ExitStack() as stack:
        stores = {}
        for start in range(0, len(samples), 12):
            page = Image.new("RGB", (1280, 805), "#17283b")
            draw = ImageDraw.Draw(page)
            draw.text((12, 8), "Dataset health review", font=font(21, True), fill="white")
            for j, sample in enumerate(samples[start:start + 12]):
                row = by_id[sample["image_id"]]
                ref = row["image_ref"]
                if ref["path"] not in stores:
                    stores[ref["path"]] = stack.enter_context(ImageStore(Path(ref["path"])))
                with stores[ref["path"]].open(ref["member"]) as stream, Image.open(stream) as image:
                    image = ImageOps.exif_transpose(image).convert("RGB")
                x, y = (j % 4) * 320, 38 + (j // 4) * 250
                thumb = ImageOps.contain(image, (308, 215))
                page.paste(thumb, (x + (320 - thumb.width) // 2, y + (215 - thumb.height) // 2))
                draw.text((x + 6, y + 218), f"{start + j + 1:03} {sample['category']}", font=font(16), fill="white")
            page.save(output / f"sheet_{start // 12 + 1:02}.jpg", quality=92)
    links = "".join(f'<p><a href="{html.escape(p.name)}">{html.escape(p.name)}</a></p>' for p in sorted(output.glob("*.jpg")))
    (output / "index.html").write_text("<!doctype html><meta charset='utf-8'><title>Health review</title>" + links, encoding="utf8")


def summarize(rows, evidence, samples, qwen):
    by_flag, by_box, sources, classes = Counter(), Counter(), defaultdict(Counter), defaultdict(Counter)
    groups = defaultdict(list)
    qstatuses, qissues = Counter(), Counter()
    area = defaultdict(list)
    for r in rows:
        ident, source = r["image_id"], r["primary_source"]
        e = evidence[ident]
        by_flag.update(e["flags"])
        by_box.update(e["box_flags"])
        sources[source].update(e["flags"])
        sources[source]["records"] += 1
        groups[r["split_group_id"]].append(r)
        for target in {a["target"] for a in r["annotations"]}:
            classes[target].update(e["flags"])
            classes[target]["records"] += 1
        for a in r["annotations"]:
            b = a["box"]
            area[a["source"] + "/" + a["target"]].append((b[2] - b[0]) * (b[3] - b[1]))
        if ident in qwen:
            pred = qwen[ident].get("prediction", {})
            qstatuses[pred.get("status", "error")] += 1
            qissues.update(pred.get("issues", []))
    percentiles = {k: {"boxes": len(v), "p10_p50_p90": [float(n) for n in np.percentile(v, [10, 50, 90])]}
                   for k, v in sorted(area.items())}
    return {"records": len(rows), "groups": len(groups), "boxes": sum(len(r["annotations"]) for r in rows),
            "multi_record_groups": sum(len(v) > 1 for v in groups.values()),
            "extra_records_in_groups": len(rows) - len(groups),
            "multi_class_records": sum(len({a["target"] for a in r["annotations"]}) > 1 for r in rows),
            "flags_by_record": dict(by_flag), "box_flag_events": dict(by_box),
            "flags_by_primary_source": {k: dict(v) for k, v in sorted(sources.items())},
            "flags_by_class": {k: dict(v) for k, v in sorted(classes.items())},
            "box_area_by_source_class": percentiles,
            "qwen_matched": sum(r["image_id"] in qwen for r in rows),
            "qwen_status": dict(qstatuses), "qwen_issues": dict(qissues),
            "sample_counts": dict(Counter(s["category"] for s in samples)),
            "limitations": "Flags overlap. Padding and geometry are heuristic. Qwen covers exact matched records only. "
                           "Source annotations and absent boxes cannot establish clinical completeness."}


def run(root, qwen_path, output, results, workers):
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads((root / "run.json").read_text(encoding="utf8"))
    for name, digest in manifest["outputs"].items():
        if file_hash(root / name) != digest:
            raise ValueError(f"Input checksum mismatch: {name}")
    rows = [r for split in ("train", "valid", "test") for r in jsonl(root / f"{split}.jsonl")]
    if len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate image IDs")
    qwen = {r["id"]: r for r in jsonl(qwen_path)} if qwen_path.exists() else {}
    for r in rows:
        if r["image_id"] in qwen and qwen[r["image_id"]]["sha256"] != r["sha256"]:
            raise ValueError("Qwen image hash mismatch")
    cv2.setNumThreads(1)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=output.name + ".building-", dir=output.parent) as tmp:
        stage = Path(tmp) / "audit"
        stage.mkdir()
        with ExitStack() as stack:
            stores = {p: stack.enter_context(ImageStore(Path(p))) for p in sorted({r["image_ref"]["path"] for r in rows})}

            def inspect(row):
                ref = row["image_ref"]
                with stores[ref["path"]].open(ref["member"]) as stream:
                    raw = stream.read()
                if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                    raise ValueError("Source image hash mismatch")
                spatial = image_metrics(raw)
                flags, boxes = health_flags(row, spatial, qwen.get(row["image_id"]))
                return {"image_id": row["image_id"], "spatial": spatial, "flags": flags, "box_flags": boxes}

            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(workers) as pool:
                evidence = {r["image_id"]: r for r in pool.map(inspect, rows)}
        samples = choose_samples(rows, evidence)
        summary = summarize(rows, evidence, samples, qwen)
        write_lines(stage / "metrics.jsonl", evidence.values())
        write_json(stage / "sample.json", {"seed": 42, "samples": samples})
        sheets(rows, samples, stage / "sheets")
        write_json(stage / "run.json", {"parent_run_sha256": file_hash(root / "run.json"),
                   "qwen_sha256": file_hash(qwen_path) if qwen_path.exists() else None,
                   "script_sha256": file_hash(Path(__file__)), "opencv": cv2.__version__,
                   "outputs": {name: file_hash(stage / name) for name in ("metrics.jsonl", "sample.json")}})
        os.replace(stage, output)
    results.mkdir(parents=True, exist_ok=True)
    write_json(results / "summary.json", summary)
    return {k: summary[k] for k in ("records", "groups", "flags_by_record", "box_flag_events", "sample_counts")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--qwen", type=Path, default=QWEN)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.workers < 1:
        p.error("workers must be positive")
    print(json.dumps(run(args.root, args.qwen, args.output, args.results, args.workers), indent=2))


if __name__ == "__main__":
    main()
