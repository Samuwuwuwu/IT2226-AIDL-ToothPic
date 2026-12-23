"""Audit projected source boxes without changing the canonical annotations."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from aidl_ml.detection import CLASSES
from aidl_ml.detection.box_consistency import (
    compare_sources,
    original_evidence,
    quantiles,
    source_representatives,
)
from aidl_ml.detection.data import sha
from aidl_ml.detection.dataset_export import OFFICIAL_ROOT
from aidl_ml.detection.diagnostics import match_boxes
from aidl_ml.detection.geometry import card, sheets
from aidl_ml.detection.review import iou


def run(root, output):
    if output.exists():
        raise FileExistsError(output)
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf8"))
    output.mkdir(parents=True)
    cells = defaultdict(lambda: defaultdict(list))
    pairs = defaultdict(lambda: {"images": 0, "matches": [], "ratios": [], "broad": Counter()})
    samples = defaultdict(list)
    with (root / "manifest.jsonl").open(encoding="utf8") as f:
        for r in map(json.loads, f):
            if r.get("status") != "accepted" or r["split"] not in ("train", "valid"):
                continue
            reps = source_representatives(r, original_evidence(r))
            width, height = r["metrics"]["width"], r["metrics"]["height"]
            by_class = defaultdict(dict)
            for (c, s), boxes in reps.items():
                by_class[c][s] = boxes
                cell = cells[c, s]
                cell["boxes_per_image"].append(len(boxes))
                cell["same_class_overlap_pairs"].append(sum(
                    iou(a, b) >= .5 for a, b in combinations(boxes, 2)))
                for index, b in enumerate(boxes):
                    x1, y1, x2, y2 = b
                    w, h = x2-x1, y2-y1
                    cx, cy = (x1+x2)/2, (y1+y2)/2
                    for key, value in (("width", w), ("height", h), ("area", w*h),
                                       ("pixel_aspect", w*width/(h*height)), ("center_x", cx), ("center_y", cy)):
                        cell[key].append(value)
                    cell["center_grid"].append((min(2, int(cx*3)), min(2, int(cy*3))))
                item = {"id": r["image_id"], "group": r["split_group_id"], "source": s, "class": c,
                        "path": provenance[r["image_id"]]["image_path"], "boxes": boxes,
                        "label": r["image_id"][4:16]}
                samples[c, s].append(item)
            for c, sources in by_class.items():
                for left, right in combinations(sorted(sources), 2):
                    result = compare_sources(sources[left], sources[right])
                    pair = pairs[c, left, right]
                    pair["images"] += 1
                    pair["matches"].extend(x for x, _ in result["matches"])
                    pair["ratios"].extend(x for _, x in result["matches"])
                    pair["broad"].update({"left": result["left_broad"], "right": result["right_broad"]})
    report = {"manifest_sha256": sha(root / "manifest.jsonl"), "scope": "accepted train and valid only",
              "location": "Normalized image position, not tooth or mouth segmentation",
              "cells": {}, "shared_photo_source_pairs": {}}
    for (c, s), values in sorted(cells.items()):
        result = {k: quantiles(v) for k, v in values.items() if k != "center_grid"}
        result.update({"images": len(values["boxes_per_image"]), "boxes": len(values["area"]),
                       "center_grid_3x3": {f"{x},{y}": n for (x, y), n in Counter(values["center_grid"]).items()}})
        report["cells"][f"{c}/{s}"] = result
    for (c, a, b), p in sorted(pairs.items()):
        report["shared_photo_source_pairs"][f"{c}/{a}/{b}"] = {
            "images": p["images"], "matched_boxes": len(p["matches"]), "iou": quantiles(p["matches"]),
            "area_ratio": quantiles(p["ratios"]), "broad_cover_counts": dict(p["broad"])}
    for c in CLASSES:
        cards = []
        for (cls, source), items in sorted(samples.items()):
            if cls != c:
                continue
            ranked = sorted(items, key=lambda a: hashlib.sha256(("42:"+a["id"]).encode()).digest())
            seen = set()
            for item in ranked:
                if item["group"] in seen:
                    continue
                seen.add(item["group"])
                for box in item["boxes"]:
                    # All boxes are represented in the numerical audit. Show the first on the card.
                    cards.append(card(item["path"], item, box))
                    break
                if len(seen) == 2:
                    break
        sheets(cards, output / c, f"{c} | projected source boxes | one box per card")
    (output / "geometry.json").write_text(json.dumps(report, indent=2), encoding="utf8")


def teacher_preview(root, output, device):
    """Compare the existing teacher's proposals with source boxes without replacing labels."""
    from ultralytics import YOLO

    from aidl_ml.detection.checkpoint_provenance import verify_checkpoint
    from aidl_ml.detection.failure_detector import load_rows, rank

    checkpoint = Path("ml/checkpoints/toothpic_detector/best.pt")
    verify_checkpoint(checkpoint)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    rows = load_rows(root)
    buckets = defaultdict(list)
    for r in rows:
        for s, refs in r["references"].items():
            for c in {a["target"] for a in refs}:
                buckets[c, s].append(r)
    selected = {}
    for (c, s), items in sorted(buckets.items()):
        seen = set()
        for r in sorted(items, key=lambda r: rank(r["id"])):
            if r["group"] not in seen:
                selected[r["id"]] = r
                seen.add(r["group"])
            if len(seen) == 4:
                break
    model = YOLO(str(checkpoint))
    if list(model.names.values()) != list(CLASSES):
        raise ValueError("Unexpected teacher classes")
    cells = defaultdict(lambda: {"reference": 0, "matched": 0, "iou": [], "area_ratio": []})
    selected = list(selected.values())
    with (output / "proposals.jsonl").open("w", encoding="utf8") as f:
        for start in range(0, len(selected), 8):
            batch = selected[start:start+8]
            results = model.predict([r["path"] for r in batch], device=device, imgsz=640, conf=.35,
                                    iou=.5, max_det=300, verbose=False, save=False)
            for r, result in zip(batch, results, strict=True):
                predictions = [{"target": CLASSES[int(c)], "box": b, "score": float(s)}
                    for c, b, s in zip(result.boxes.cls.tolist(), result.boxes.xyxyn.tolist(),
                                       result.boxes.conf.tolist(), strict=True)]
                for source, refs in r["references"].items():
                    matches, _, missing = match_boxes(refs, predictions, threshold=.2)
                    for a in refs:
                        cells[a["target"], source]["reference"] += 1
                    for ai, pi, overlap in matches:
                        a, p = refs[ai], predictions[pi]
                        cell = cells[a["target"], source]
                        cell["matched"] += 1
                        cell["iou"].append(overlap)
                        def area(box):
                            return (box[2]-box[0])*(box[3]-box[1])
                        cell["area_ratio"].append(area(p["box"])/area(a["box"]))
                        f.write(json.dumps({"image_id": r["id"], "source": source, "reference": a,
                                            "proposal": p, "iou": overlap}) + "\n")
                    for ai in missing:
                        f.write(json.dumps({"image_id": r["id"], "source": source,
                                            "reference": refs[ai], "proposal": None}) + "\n")
    report = {"manifest_sha256": sha(root / "manifest.jsonl"), "teacher_sha256": sha(checkpoint),
              "sample_images": len(selected), "selection": "up to four families per class/source",
              "matching": "same class, IoU >= 0.2, teacher confidence >= 0.35",
              "limitation": "Teacher trained on canonical sources. Proposals are exploratory and unverified.",
              "cells": {f"{c}/{s}": {"reference": v["reference"], "matched": v["matched"],
                        "iou": quantiles(v["iou"]), "proposal_area_over_reference": quantiles(v["area_ratio"])}
                        for (c, s), v in sorted(cells.items())}}
    (output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    teacher_sheets(root, output)


def teacher_sheets(root, output):
    from aidl_ml.detection.failure_detector import load_rows, rank
    from aidl_ml.detection.failure_review import diverse

    rows = {r["id"]: r for r in load_rows(root)}
    examples = defaultdict(list)
    with (output / "proposals.jsonl").open(encoding="utf8") as f:
        for item in map(json.loads, f):
            if item["proposal"] is not None:
                r = rows[item["image_id"]]
                examples[item["reference"]["target"]].append({
                    "id": r["id"], "group": r["group"], "path": r["path"], "source": item["source"],
                    "class": item["reference"]["target"], "label": f'IoU {item["iou"]:.2f}',
                    "reference": item["reference"]["box"], "proposal": item["proposal"]["box"]})
    for c, items in examples.items():
        items.sort(key=lambda r: rank(r["id"]))
        cards = [card(r["path"], r, r["reference"], r["proposal"]) for r in diverse(items, 18)]
        sheets(cards, output / c, f"{c} | green: source | orange: teacher proposal")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--teacher-preview", action="store_true")
    p.add_argument("--teacher-sheets", action="store_true")
    p.add_argument("--device", default="0")
    args = p.parse_args()
    if args.teacher_sheets:
        teacher_sheets(OFFICIAL_ROOT, args.output)
    elif args.teacher_preview:
        teacher_preview(OFFICIAL_ROOT, args.output, args.device)
    else:
        run(OFFICIAL_ROOT, args.output)
