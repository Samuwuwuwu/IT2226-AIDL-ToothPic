"""Audit source box geometry and same-class localization on validation."""

import argparse
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from aidl_ml.detection import CLASSES
from aidl_ml.detection.diagnostics import font, match_boxes
from aidl_ml.detection.review import iou
from aidl_ml.detection.train import digest


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def contains_center(outer, inner):
    x, y = (inner[0] + inner[2]) / 2, (inner[1] + inner[3]) / 2
    return outer[0] <= x <= outer[2] and outer[1] <= y <= outer[3]


def loose_pairs(annotations, predictions, unmatched_p, unmatched_a):
    """Pair remaining same-class boxes by center containment, one to one."""
    pairs = []
    for ai in unmatched_a:
        for pi in unmatched_p:
            a, p = annotations[ai], predictions[pi]
            if a["target"] != p["target"]:
                continue
            pc = contains_center(a["box"], p["box"])
            rc = contains_center(p["box"], a["box"])
            if pc or rc:
                pairs.append((int(pc) + int(rc), iou(a["box"], p["box"]), ai, pi, pc, rc))
    used_a, used_p, recovered = set(), set(), []
    for _, overlap, ai, pi, pc, rc in sorted(pairs, reverse=True):
        if ai not in used_a and pi not in used_p:
            used_a.add(ai)
            used_p.add(pi)
            recovered.append({"annotation": ai, "prediction": pi, "iou": overlap,
                              "prediction_center_in_reference": pc, "reference_center_in_prediction": rc,
                              "area_ratio": area(predictions[pi]["box"]) / area(annotations[ai]["box"])})
    return recovered


def quantile(values, fraction):
    values = sorted(values)
    if not values:
        return None
    pos = (len(values) - 1) * fraction
    lo, hi = math.floor(pos), math.ceil(pos)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def distribution(values):
    return {"p10": quantile(values, .1), "median": quantile(values, .5), "p90": quantile(values, .9)}


def projection_expansion(box, transform):
    """Compare an enclosing rectangle with its projected quadrilateral."""
    x1, y1, x2, y2 = box
    points = []
    for x, y in ((x1, y1), (x2, y1), (x2, y2), (x1, y2)):
        p = [sum(row[i] * v for i, v in enumerate((x, y, 1))) for row in transform]
        points.append((p[0] / p[2], p[1] / p[2]))
    polygon = abs(sum(points[i][0] * points[(i + 1) % 4][1] -
                      points[(i + 1) % 4][0] * points[i][1] for i in range(4))) / 2
    envelope = ((max(p[0] for p in points) - min(p[0] for p in points)) *
                (max(p[1] for p in points) - min(p[1] for p in points)))
    return envelope / polygon if polygon > 0 else None


def registry_projection(registry, provenance):
    values = defaultdict(list)
    with registry.open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["image_id"] not in provenance:
                continue
            selected = provenance[row["image_id"]]["source_annotations"]
            wanted = {(a["source"], a["source_image"], a["target"], tuple(a["box"])) for a in selected}
            for evidence in row["evidence"]:
                for original, projected in zip(evidence["original"], evidence["projected"]):
                    key = (evidence["source"], evidence["name"], projected["target"], tuple(projected["box"]))
                    if key in wanted:
                        expansion = projection_expansion(original["box"], evidence["to_canonical"])
                        if expansion is not None:
                            values[evidence["source"], projected["target"]].append(
                                (evidence["match"]["method"], expansion))
    return values


def sample(items, count=2):
    ordered = sorted(items, key=lambda x: hashlib.sha256(
        f'42:{x["id"]}:{x["index"]}'.encode()).digest())
    selected, images = [], set()
    for item in ordered:
        if item["id"] not in images:
            selected.append(item)
            images.add(item["id"])
            if len(selected) == count:
                break
    return selected


def card(path, item, reference, prediction=None):
    with Image.open(path) as image:
        image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    w, h = image.size

    def rectangle(box, color):
        draw.rectangle(tuple(v * (w if i % 2 == 0 else h) for i, v in enumerate(box)),
                       outline=color, width=max(3, round(w / 140)))

    rectangle(reference, "#20E56D")
    if prediction is not None:
        rectangle(prediction, "#FF9A26")
    thumb = ImageOps.contain(image, (470, 315))
    result = Image.new("RGB", (490, 385), "#182332")
    result.paste(thumb, ((490 - thumb.width) // 2, (315 - thumb.height) // 2))
    d = ImageDraw.Draw(result)
    d.text((12, 320), f'{item["source"]} | {item["class"]}', fill="white", font=font(18))
    d.text((12, 347), item["label"], fill="#B9C9DD", font=font(15))
    return result


def sheets(cards, output, title):
    output.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(cards), 9):
        sheet = Image.new("RGB", (1470, 1210), "#101827")
        ImageDraw.Draw(sheet).text((12, 8), title, fill="white", font=font(20))
        for j, image in enumerate(cards[start:start + 9]):
            sheet.paste(image, ((j % 3) * 490, 55 + (j // 3) * 385))
        sheet.save(output / f"sheet_{start // 9 + 1:02d}.jpg", quality=89)


def run(checkpoint, data, registry, output, device):
    from ultralytics import YOLO

    started = time.monotonic()
    root = data.resolve().parent
    all_rows = json.loads((root / "provenance.json").read_text(encoding="utf8"))
    provenance = {i: r for i, r in all_rows.items() if r["split"] == "valid"}
    images = sorted((root / "images/valid").iterdir())
    output.mkdir(parents=True, exist_ok=False)
    projected = registry_projection(registry, provenance)
    model = YOLO(str(checkpoint))
    if list(model.names.values()) != list(CLASSES):
        raise ValueError("Unexpected checkpoint classes")
    sizes, refs, mismatches, counts = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(Counter)
    predictions_by_id = {}
    for start in range(0, len(images), 8):
        paths = images[start:start + 8]
        results = model.predict([str(p) for p in paths], device=device, imgsz=640,
                                conf=.25, iou=.7, verbose=False)
        for path, result in zip(paths, results):
            row = provenance[path.stem]
            annotations = row["source_annotations"]
            preds = [{"target": CLASSES[int(c)], "box": b} for c, b in
                     zip(result.boxes.cls.tolist(), result.boxes.xyxyn.tolist())]
            predictions_by_id[path.stem] = (path, annotations, preds)
            matches, up, ua = match_boxes(annotations, preds)
            recovered = loose_pairs(annotations, preds, up, ua)
            for ai, a in enumerate(annotations):
                key = a["source"], a["target"]
                x1, y1, x2, y2 = a["box"]
                sizes[key].append((area(a["box"]), x2 - x1, y2 - y1))
                refs[key].append({"id": path.stem, "index": ai, "source": key[0], "class": key[1],
                                  "label": f'Reference area {100 * area(a["box"]):.1f}% of image'})
                counts[key]["references"] += 1
            for ai, _, _ in matches:
                a = annotations[ai]
                counts[a["source"], a["target"]]["iou50_matches"] += 1
            for pair in recovered:
                a = annotations[pair["annotation"]]
                key = a["source"], a["target"]
                counts[key]["center_recovered"] += 1
                if pair["prediction_center_in_reference"] and pair["reference_center_in_prediction"]:
                    counts[key]["mutual_center"] += 1
                ratio = pair["area_ratio"]
                label = "larger" if ratio > 2 else "smaller" if ratio < .5 else "similar"
                counts[key]["center_" + label] += 1
                mismatches[a["target"], label].append({"id": path.stem, "index": pair["annotation"],
                    "prediction": pair["prediction"], "source": a["source"], "class": a["target"],
                    "label": f'IoU {pair["iou"]:.2f} | prediction/reference area {ratio:.1f}x'})

    groups = {}
    for key, values in sorted(sizes.items()):
        source, cls = key
        transforms = projected.get(key, [])
        groups[source + "/" + cls] = {"boxes": len(values),
            "area": distribution([v[0] for v in values]), "width": distribution([v[1] for v in values]),
            "height": distribution([v[2] for v in values]), "matching": dict(counts[key]),
            "projection_methods": dict(Counter(method for method, _ in transforms)),
            "envelope_expansion": distribution([v for _, v in transforms])}

    ref_cards, ref_sample = [], []
    for key in sorted(refs):
        for item in sample(refs[key]):
            path, annotations, _ = predictions_by_id[item["id"]]
            ref_cards.append(card(path, item, annotations[item["index"]]["box"]))
            ref_sample.append(item)
    sheets(ref_cards, output / "references", "Source reference boxes | green: selected annotation")
    mismatch_cards, mismatch_sample = [], []
    for key in sorted(mismatches):
        for item in sample(mismatches[key], 1):
            path, annotations, preds = predictions_by_id[item["id"]]
            mismatch_cards.append(card(path, item, annotations[item["index"]]["box"],
                                       preds[item["prediction"]]["box"]))
            mismatch_sample.append(item)
    sheets(mismatch_cards, output / "center_mismatches", "Green: reference | orange: same-class prediction")
    report = {"split": "val", "checkpoint_sha256": digest(checkpoint), "confidence": .25,
              "nms_iou": .7, "standard_match_iou": .5, "groups": groups,
              "reference_examples": ref_sample, "mismatch_examples": mismatch_sample,
              "elapsed_seconds": round(time.monotonic() - started, 2),
              "limitations": ["Centers are a localization diagnostic and can reward oversized boxes.",
                "Source annotations lack a consistent tooth-instance mask or lesion extent label.",
                "Projected rectangles enclose transformed source boxes and can expand under rotation.",
                "Source/class groups count reference boxes from that source only."]}
    (output / "geometry.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/detection/v3_source/dataset.yaml"))
    p.add_argument("--registry", type=Path, default=Path("data/curated/dental_registry_v1/manifest.jsonl"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="0")
    args = p.parse_args()
    run(args.checkpoint, args.data, args.registry, args.output, args.device)


if __name__ == "__main__":
    main()
