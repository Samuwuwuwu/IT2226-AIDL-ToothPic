"""Summarize saved validation predictions without treating absent labels as negatives."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from aidl_ml.detection import CLASSES
from aidl_ml.detection.data import sha
from aidl_ml.detection.dataset_export import OFFICIAL_ROOT
from aidl_ml.detection.diagnostics import match_boxes
from aidl_ml.detection.geometry import contains_center, loose_pairs
from aidl_ml.detection.review import iou


def area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def measure_image(annotations, predictions):
    """Return one record per reference and counts for image-level agreement."""
    matches, _, _ = match_boxes(annotations, predictions, 0.5)
    matched = {ai for ai, _, _ in matches}
    known = {a["target"] for a in annotations}
    predicted = {p["target"] for p in predictions}
    references = []
    for ai, a in enumerate(annotations):
        same = [(iou(a["box"], p["box"]), pi) for pi, p in enumerate(predictions)
                if p["target"] == a["target"]]
        other = [(iou(a["box"], p["box"]), pi) for pi, p in enumerate(predictions)
                 if p["target"] != a["target"]]
        best_same = max(same, default=(0, None))
        best_other = max(other, default=(0, None))
        outcome = "matched" if ai in matched else "localization" if same else "missed_class"
        wrong = (predictions[best_other[1]]["target"]
                 if ai not in matched and best_other[0] >= 0.5 else None)
        record = {"class": a["target"], "source": a["source"], "outcome": outcome,
                  "wrong_class": wrong}
        if outcome == "localization":
            p = predictions[best_same[1]]
            record.update(best_iou=best_same[0], area_ratio=area(p["box"]) / max(area(a["box"]), 1e-12))
        references.append(record)
    unknown = Counter(p["target"] for p in predictions if p["target"] not in known)
    return references, known, predicted, unknown


def spatial_agreement(annotations, predictions):
    """Compare strict and existing center matches with non-exclusive region coverage."""
    strict, unmatched_p, unmatched_a = match_boxes(annotations, predictions)
    loose = loose_pairs(annotations, predictions, unmatched_p, unmatched_a)
    counts = defaultdict(Counter)
    same_intersection_classes = set()
    for a in annotations:
        c = counts[a["target"]]
        c["references"] += 1
        same, any_class = False, False
        same_intersection, any_intersection = False, False
        for p in predictions:
            close = contains_center(a["box"], p["box"]) or contains_center(p["box"], a["box"])
            any_class |= close
            same |= close and p["target"] == a["target"]
            intersects = iou(a["box"], p["box"]) > 0
            any_intersection |= intersects
            same_intersection |= intersects and p["target"] == a["target"]
        c["same_class_center_covered"] += same
        c["any_class_center_covered"] += any_class
        c["same_class_intersection"] += same_intersection
        c["any_class_intersection"] += any_intersection
        if same_intersection:
            same_intersection_classes.add(a["target"])
    for cls in counts:
        counts[cls]["positive_photos"] += 1
        counts[cls]["predicted_positive_photos"] += int(any(p["target"] == cls for p in predictions))
    for cls in same_intersection_classes:
        counts[cls]["same_class_intersection_photos"] += 1
    strict_classes, loose_classes, mutual_classes = set(), set(), set()
    for ai, _, _ in strict:
        cls = annotations[ai]["target"]
        counts[cls]["strict_matches"] += 1
        strict_classes.add(cls)
    for pair in loose:
        cls = annotations[pair["annotation"]]["target"]
        counts[cls]["center_extra"] += 1
        mutual = pair["prediction_center_in_reference"] and pair["reference_center_in_prediction"]
        counts[cls]["mutual_center_extra"] += int(mutual)
        if mutual:
            mutual_classes.add(cls)
        counts[cls]["oversized_center_extra"] += int(pair["area_ratio"] > 2)
        loose_classes.add(cls)
    for cls in strict_classes:
        counts[cls]["strict_photos"] += 1
    for cls in strict_classes | loose_classes:
        counts[cls]["center_photos"] += 1
    for cls in strict_classes | mutual_classes:
        counts[cls]["mutual_center_photos"] += 1
    return counts


def summarize(records, provenance):
    classes = {c: {"boxes": Counter(), "images": Counter(), "wrong_classes": Counter(),
                   "local_iou": [], "local_area_ratio": [], "overlap_area_ratio": [],
                   "localization_detail": Counter()} for c in CLASSES}
    sources = defaultdict(lambda: defaultdict(Counter))
    spatial = defaultdict(Counter)
    for ident, predictions in records.items():
        row = provenance[ident]
        for cls, counts in spatial_agreement(row["source_annotations"], predictions).items():
            spatial[cls].update(counts)
        references, known, predicted, unknown = measure_image(row["source_annotations"], predictions)
        for c in CLASSES:
            images = classes[c]["images"]
            images["known_positive"] += c in known
            images["known_positive_predicted"] += c in known and c in predicted
            images["unlabelled_predicted"] += c not in known and c in predicted
            classes[c]["boxes"]["unlabelled_predictions"] += unknown[c]
        for ref in references:
            c, outcome = ref["class"], ref["outcome"]
            item = classes[c]
            item["boxes"][outcome] += 1
            source = sources[ref["source"]][c]
            source[outcome] += 1
            if ref["wrong_class"]:
                item["wrong_classes"][ref["wrong_class"]] += 1
                source["wrong_class_overlap"] += 1
            if outcome == "localization":
                item["local_iou"].append(ref["best_iou"])
                item["local_area_ratio"].append(ref["area_ratio"])
                overlap = ref["best_iou"]
                detail = "zero_overlap" if overlap == 0 else "below_threshold" if overlap < 0.5 else "match_taken"
                item["localization_detail"][detail] += 1
                if overlap > 0:
                    item["overlap_area_ratio"].append(ref["area_ratio"])
    for item in classes.values():
        for field in ("local_iou", "local_area_ratio", "overlap_area_ratio"):
            values = item.pop(field)
            item["median_" + field] = median(values) if values else None
    return {"classes": classes, "annotation_sources": sources, "spatial_agreement": spatial}


def summarize_manifest(root, ids):
    """Count original labels and raster declarations for the same validation IDs."""
    originals, primary, labels, found = Counter(), Counter(), defaultdict(Counter), set()
    with (root / "manifest.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            ident = row.get("image_id")
            if ident not in ids or row.get("status") != "accepted":
                continue
            if ident in found:
                raise ValueError("Duplicate validation manifest record")
            found.add(ident)
            originals[row["originality"]] += 1
            primary[row["primary_source"]] += 1
            for a in row["annotations"]:
                labels[a["target"]][(a["source"], a.get("original_label", ""))] += 1
    if found != ids:
        raise ValueError("Missing validation manifest records")
    return {"originality": originals, "primary_sources": primary,
            "original_labels": {c: [{"source": s, "label": label, "boxes": n}
                                     for (s, label), n in counts.most_common()]
                                for c, counts in labels.items()}}


def run(review, root=OFFICIAL_ROOT):
    summary = json.loads((review / "summary.json").read_text(encoding="utf8"))
    export = json.loads((root / "export.json").read_text(encoding="utf8"))
    if (summary["split"] != "val" or sha(review / "predictions.jsonl") != summary["predictions_sha256"]
            or summary["manifest_sha256"] != export["files_sha256"]["manifest.jsonl"]
            or sha(root / "manifest.jsonl") != summary["manifest_sha256"]
            or sha(root / "provenance.json") != export["files_sha256"]["provenance.json"]):
        raise ValueError("Review predictions or dataset provenance have changed")
    provenance = {k: v for k, v in json.loads((root / "provenance.json").read_text(encoding="utf8")).items()
                  if v["split"] == "valid"}
    records = {}
    with (review / "predictions.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["image_id"] in records:
                raise ValueError("Duplicate validation prediction")
            records[row["image_id"]] = row["boxes"]
    if set(records) != set(provenance) or len(records) != summary["validation_photos"]:
        raise ValueError("Review does not cover the frozen validation split")
    result = summarize(records, provenance)
    result["manifest"] = summarize_manifest(root, set(provenance))
    result["settings"] = {k: summary[k] for k in ("split", "validation_photos", "checkpoint_sha256",
                          "manifest_sha256", "predictions_sha256", "confidence", "nms_iou", "match_iou", "imgsz")}
    (review / "analysis.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    args = parser.parse_args()
    result = run(args.review)
    print(json.dumps({c: v["boxes"] for c, v in result["classes"].items()}, indent=2))


if __name__ == "__main__":
    main()
