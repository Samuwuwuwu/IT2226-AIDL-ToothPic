"""Audit validation annotation coverage and make reproducible detection examples."""

import argparse
import hashlib
import html
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from aidl_ml.detection import CLASSES
from aidl_ml.detection.data import SOURCE_SCOPES
from aidl_ml.detection.review import iou
from aidl_ml.detection.train import digest


def match_boxes(annotations, predictions, threshold=0.5):
    """Match same-class boxes greedily by descending IoU at one operating point."""
    pairs = sorted(((iou(a["box"], p["box"]), ai, pi)
                    for ai, a in enumerate(annotations)
                    for pi, p in enumerate(predictions) if a["target"] == p["target"]),
                   reverse=True)
    matched_a, matched_p, matches = set(), set(), []
    for overlap, ai, pi in pairs:
        if overlap < threshold:
            break
        if ai not in matched_a and pi not in matched_p:
            matched_a.add(ai)
            matched_p.add(pi)
            matches.append((ai, pi, overlap))
    return (matches, [i for i in range(len(predictions)) if i not in matched_p],
            [i for i in range(len(annotations)) if i not in matched_a])


def audit_coverage(records):
    sources, kinds, ignored = {}, Counter(), Counter()
    duplicate_pairs = 0
    for row in records:
        annotations = row["source_annotations"]
        kinds.update(a["kind"] for a in annotations)
        ignored.update(r["reason"] for r in row["ignored_regions"])
        for i, a in enumerate(annotations):
            for b in annotations[i + 1:]:
                if a["target"] == b["target"] and iou(a["box"], b["box"]) >= 0.9:
                    duplicate_pairs += 1
        for source in row["sources"]:
            entry = sources.setdefault(source, {"images": 0, "classes": {}})
            entry["images"] += 1
            for cls in CLASSES:
                boxes = [a for a in annotations if a["source"] == source and a["target"] == cls]
                counts = entry["classes"].setdefault(cls, {"reference_images": 0,
                    "reference_boxes": 0, "assumed_scope_images": 0,
                    "in_scope_without_reference": 0})
                counts["reference_images"] += bool(boxes)
                counts["reference_boxes"] += len(boxes)
                in_scope = cls in SOURCE_SCOPES.get(source, [])
                counts["assumed_scope_images"] += in_scope
                counts["in_scope_without_reference"] += in_scope and not boxes
    return {"images": len(records), "annotation_kinds": dict(kinds),
            "ignored_regions": dict(ignored), "same_class_box_pairs_iou_ge_0_9": duplicate_pairs,
            "multi_source_images": sum(len(r["sources"]) > 1 for r in records),
            "sources": sources, "limitations": [
                "All exported validation images are source-positive. No exhaustive negative certification is available.",
                "Source scope is an assumption. An in-scope image without a class box has unknown status.",
                "Excluded regions are retained in provenance and are not ignored by standard YOLO evaluation.",
                "Source subsets can overlap. Matching against available boxes can overstate false positives."]}


def select_examples(candidates, count, seed):
    """Select distinct images, preferring source diversity, with a stable hash order."""
    def rank(item):
        key = f'{seed}:{item["outcome"]}:{item["class"]}:{item["image_id"]}:{item["index"]}'
        return hashlib.sha256(key.encode()).digest()

    ordered = sorted(candidates, key=rank)
    selected, images, sources = [], set(), set()
    for diverse in (True, False):
        for item in ordered:
            if len(selected) >= count:
                return selected
            if item["image_id"] in images or (diverse and item["source"] in sources):
                continue
            selected.append(item)
            images.add(item["image_id"])
            sources.add(item["source"])
    return selected


def font(size):
    for name in ("segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def render_card(path, item, annotations, predictions):
    colors = {"TP": "#27D66B", "FP": "#FF9A26", "FN": "#F34255"}
    with Image.open(path) as im:
        im = im.convert("RGB")
    w, h = im.size
    draw = ImageDraw.Draw(im)

    def box(coords, color, width):
        draw.rectangle(tuple(v * (w if i % 2 == 0 else h) for i, v in enumerate(coords)),
                       outline=color, width=width)

    for a in annotations:
        box(a["box"], "#69A6EE", max(1, round(w / 550)))
    for p in predictions:
        box(p["box"], "#E0AF69", max(1, round(w / 550)))
    target = annotations[item["index"]] if item["outcome"] == "FN" else predictions[item["index"]]
    box(target["box"], colors[item["outcome"]], max(3, round(w / 160)))
    thumb = ImageOps.contain(im, (470, 315))
    card = Image.new("RGB", (490, 380), "#182332")
    card.paste(thumb, ((490 - thumb.width) // 2, (315 - thumb.height) // 2))
    d = ImageDraw.Draw(card)
    score = "" if item["outcome"] == "FN" else f'  score {target["score"]:.2f}'
    d.text((12, 320), f'{item["outcome"]}  {item["class"]}{score}',
           fill=colors[item["outcome"]], font=font(19))
    d.text((12, 348), f'{item["source"]}  |  {item["image_id"][:18]}', fill="white", font=font(15))
    return card


def diagnose(checkpoint, data, output, device="0", examples=3, seed=42, confidence=0.25):
    from ultralytics import YOLO

    started = time.monotonic()
    root = data.resolve().parent
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf8"))
    images = sorted((root / "images/valid").iterdir())
    rows = [provenance[p.stem] for p in images]
    output.mkdir(parents=True, exist_ok=False)
    model = YOLO(str(checkpoint))
    if list(model.names.values()) != list(CLASSES):
        raise ValueError("Unexpected checkpoint classes")
    counts = defaultdict(Counter)
    candidates = defaultdict(list)
    results = {}
    for start in range(0, len(images), 8):
        paths = images[start:start + 8]
        predictions = model.predict([str(p) for p in paths], device=device, imgsz=640,
                                    conf=confidence, iou=0.7, verbose=False)
        for path, result in zip(paths, predictions):
            row = provenance[path.stem]
            annotations = row["source_annotations"]
            preds = [{"target": CLASSES[int(cls)], "box": box, "score": float(score)}
                     for cls, box, score in zip(result.boxes.cls.tolist(),
                                                result.boxes.xyxyn.tolist(), result.boxes.conf.tolist())]
            matches, unmatched_p, unmatched_a = match_boxes(annotations, preds)
            results[path.stem] = (path, annotations, preds)

            def add(outcome, cls, index, source):
                counts[cls][outcome] += 1
                candidates[(cls, outcome)].append({"image_id": path.stem, "class": cls,
                    "outcome": outcome, "index": index, "source": source})

            for ai, pi, _ in matches:
                add("TP", annotations[ai]["target"], pi, annotations[ai]["source"])
            for pi in unmatched_p:
                add("FP", preds[pi]["target"], pi, "+".join(row["sources"]))
            for ai in unmatched_a:
                add("FN", annotations[ai]["target"], ai, annotations[ai]["source"])

    chosen = []
    for cls in CLASSES:
        for outcome in ("TP", "FP", "FN"):
            chosen.extend(select_examples(candidates[(cls, outcome)], examples, seed))
    cards = []
    for i, item in enumerate(chosen):
        path, annotations, preds = results[item["image_id"]]
        card = render_card(path, item, annotations, preds)
        filename = f'example_{i:03d}.jpg'
        card.save(output / filename, quality=90)
        cards.append((filename, item))
    for start in range(0, len(cards), 9):
        sheet = Image.new("RGB", (1470, 1210), "#101827")
        d = ImageDraw.Draw(sheet)
        d.text((12, 8), "Green: matched  |  Orange: unmatched prediction  |  Red: missed reference",
               fill="white", font=font(20))
        for j, (filename, _) in enumerate(cards[start:start + 9]):
            with Image.open(output / filename) as card:
                sheet.paste(card, ((j % 3) * 490, 55 + (j // 3) * 380))
        sheet.save(output / f"sheet_{start // 9 + 1:02d}.jpg", quality=89)
    gallery = "".join(f'<figure><img loading="lazy" src="{name}"><figcaption>'
                      f'{html.escape(item["outcome"])} {html.escape(item["class"])}</figcaption></figure>'
                      for name, item in cards)
    (output / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>Validation examples</title>'
        '<style>main{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}'
        'figure{margin:8px}img{width:100%}</style><h1>Validation examples</h1>'
        '<p>Green: matched. Orange: unmatched prediction. Red: missed reference.</p>'
        f'<main>{gallery}</main>', encoding="utf8")
    report = {"checkpoint_sha256": digest(checkpoint), "split": "val", "confidence": confidence,
              "match_iou": 0.5, "nms_iou": 0.7, "imgsz": 640, "seed": seed,
              "counts": {c: {k: counts[c][k] for k in ("TP", "FP", "FN")} for c in CLASSES},
              "coverage": audit_coverage(rows), "examples": chosen,
              "elapsed_seconds": round(time.monotonic() - started, 2)}
    (output / "diagnostics.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/detection/v3_source/dataset.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--examples", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()
    diagnose(args.checkpoint, args.data, args.output, args.device, args.examples, args.seed, args.confidence)


if __name__ == "__main__":
    main()
