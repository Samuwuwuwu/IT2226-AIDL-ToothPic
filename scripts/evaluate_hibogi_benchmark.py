"""Evaluate shared HI Bogi predictions with COCO AP and fixed-point box metrics."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

from aidl_ml.annotation.evaluation import box_iou
from aidl_ml.annotation.schemas import xywh_to_xyxy


def select_predictions(predictions, policy, threshold=0.0):
    candidates = []
    for p in predictions:
        if policy == "strict" and p.get("canonical_class") != "caries":
            continue
        score = p.get("score") if p.get("score") is not None else 0.0
        if score >= threshold:
            candidates.append({**p, "rank": score})
    candidates.sort(key=lambda p: p["rank"], reverse=True)
    if policy == "nms":
        kept = []
        for p in candidates:
            if all(box_iou(p["box"], other["box"]) <= 0.5 for other in kept):
                kept.append(p)
        candidates = kept
    return candidates[:100]


def operating_metrics(ids, predictions, references, iou_threshold):
    tp = fp = fn = 0
    overlaps = []
    best_ious = []
    image_counts = Counter()
    grade_totals, grade_hits = Counter(), Counter()
    for image_id in ids:
        refs = references.get(image_id, [])
        preds = predictions.get(image_id, [])
        image_counts[(bool(refs), bool(preds))] += 1
        best_ious.extend(max((box_iou(p["box"], r["box"]) for p in preds), default=0.0) for r in refs)
        remaining = set(range(len(refs)))
        grade_totals.update(r["grade"] for r in refs)
        for pred in predictions.get(image_id, []):
            best, index = max(((box_iou(pred["box"], refs[i]["box"]), i) for i in remaining), default=(0, -1))
            if best >= iou_threshold:
                tp += 1
                overlaps.append(best)
                grade_hits[refs[index]["grade"]] += 1
                remaining.remove(index)
            else:
                fp += 1
        fn += len(remaining)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    image_tp, image_fp = image_counts[(True, True)], image_counts[(False, True)]
    image_fn, image_tn = image_counts[(True, False)], image_counts[(False, False)]
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1,
            "false_positives_per_image": fp / len(ids) if ids else None,
            "mean_matched_iou": statistics.mean(overlaps) if overlaps else None,
            "mean_best_iou_per_reference": statistics.mean(best_ious) if best_ious else None,
            "image_level_presence": {"tp": image_tp, "fp": image_fp, "fn": image_fn, "tn": image_tn,
                                     "sensitivity": image_tp / (image_tp + image_fn) if image_tp + image_fn else None,
                                     "specificity": image_tn / (image_tn + image_fp) if image_tn + image_fp else None},
            "recall_by_icdas": {grade: grade_hits[grade] / count for grade, count in sorted(grade_totals.items())}}


def coco_evaluation(ids, images, predictions, references):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    annotations = []
    detections = []
    for image_id in ids:
        for r in references.get(image_id, []):
            box = r["bbox"]
            annotations.append({"id": len(annotations) + 1, "image_id": image_id, "category_id": 1,
                                "bbox": box, "area": box[2] * box[3], "iscrowd": 0})
        for p in predictions.get(image_id, []):
            x1, y1, x2, y2 = p["box"]
            detections.append({"image_id": image_id, "category_id": 1,
                               "bbox": [x1, y1, x2 - x1, y2 - y1], "score": p["rank"]})
    if not annotations:
        return None
    base = {"info": {}, "images": [images[i] for i in ids],
            "categories": [{"id": 1, "name": "caries"}], "annotations": annotations}
    with contextlib.redirect_stdout(io.StringIO()):
        ground_truth = COCO()
        ground_truth.dataset = base
        ground_truth.createIndex()
        if detections:
            result = ground_truth.loadRes(detections)
        else:
            result = COCO()
            result.dataset = {**base, "annotations": []}
            result.createIndex()
        evaluator = COCOeval(ground_truth, result, "bbox")
        evaluator.params.imgIds = sorted(ids)
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return evaluator


def coco_metrics(ids, images, predictions, references):
    evaluator = coco_evaluation(ids, images, predictions, references)
    if evaluator is None:
        return None
    names = ("ap50_95", "ap50", "ap75", "ap_small", "ap_medium", "ap_large", "ar1", "ar10",
             "ar100", "ar_small", "ar_medium", "ar_large")
    return {name: float(value) if value >= 0 else None for name, value in zip(names, evaluator.stats, strict=True)}


def tune_on_pilot(pilot, remainder, rows_by_id, references, policy):
    """Choose an F1 threshold on the pilot and report it on the remaining images."""
    ranked = {i: select_predictions(rows_by_id[i]["predictions"], policy) for i in pilot | remainder}

    def measure(ids, threshold):
        predictions = {i: [p for p in ranked[i] if p["rank"] >= threshold] for i in ids}
        return operating_metrics(ids, predictions, references, 0.5)

    candidates = [(threshold / 20, measure(pilot, threshold / 20)) for threshold in range(1, 21)]
    threshold, result = max(candidates, key=lambda pair: (pair[1]["f1"] or 0,
                                                        pair[1]["precision"] or 0, pair[0]))
    return {"selected_threshold": threshold, "pilot_iou50": result,
            "remainder_iou50": measure(remainder, threshold)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--run", action="append", required=True, metavar="TEACHER=JSONL")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    manifest = json.loads((args.benchmark / "manifest.json").read_text(encoding="utf-8"))["images"]
    manifest_sha = hashlib.sha256((args.benchmark / "manifest.json").read_bytes()).hexdigest()
    reference = json.loads((args.benchmark / "reference.coco.json").read_text(encoding="utf-8"))
    images = {i["id"]: i for i in reference["images"]}
    references = defaultdict(list)
    for a in reference["annotations"]:
        references[a["image_id"]].append({"bbox": a["bbox"], "box": xywh_to_xyxy(a["bbox"]), "grade": a["icdas"]})
    all_ids = {i["id"] for i in manifest}
    pilot = {i["id"] for i in manifest if i["pilot"]}
    cohorts = {group: {i["id"] for i in manifest if i["cohort"] == group} for group in ("drive", "mild", "d0")}
    ref_areas = [a["area"] for a in reference["annotations"]]
    report = {"reference": "Source D1-D6 boxes merged as caries, D0 excluded", "images": len(all_ids),
              "cohort_images": {k: len(v) for k, v in cohorts.items()},
              "reference_summary": {"boxes": len(ref_areas),
                                    "by_icdas": dict(Counter(a["icdas"] for a in reference["annotations"])),
                                    "median_area_pixels": statistics.median(ref_areas) if ref_areas else None,
                                    "small_boxes": sum(a < 32 ** 2 for a in ref_areas),
                                    "medium_boxes": sum(32 ** 2 <= a < 96 ** 2 for a in ref_areas),
                                    "large_boxes": sum(a >= 96 ** 2 for a in ref_areas)}, "runs": {}}
    for spec in args.run:
        teacher, sep, filename = spec.partition("=")
        if not sep or teacher not in {"dino", "florence"} or teacher in report["runs"]:
            parser.error("Use unique dino=PATH and florence=PATH runs")
        metadata = json.loads(Path(filename).with_suffix(".meta.json").read_text(encoding="utf-8"))
        if metadata["teacher"] != teacher or metadata["manifest_sha256"] != manifest_sha or metadata["limit"] is not None:
            parser.error(f"{teacher} metadata does not match the full benchmark")
        rows = [json.loads(line) for line in Path(filename).read_text(encoding="utf-8").splitlines()]
        by_variant = defaultdict(dict)
        for row in rows:
            if row["image_id"] in by_variant[row["variant"]]:
                parser.error("Duplicate image and variant")
            by_variant[row["variant"]][row["image_id"]] = row
        expected = {"caries": all_ids, "decay": pilot, "visual": all_ids}
        if teacher == "florence":
            expected["caption"] = pilot
        if set(by_variant) != set(expected) or any(set(by_variant[v]) != ids for v, ids in expected.items()):
            parser.error(f"{teacher} run is incomplete or does not match the benchmark")
        run = {"variants": {}}
        for variant, rows_by_id in by_variant.items():
            scopes = {"pilot": pilot}
            if variant in {"caries", "visual"}:
                scopes.update({"full": all_ids, "remainder": all_ids - pilot, **cohorts})
            policies = ("strict",) if variant == "caption" else ("query_all", "strict", "nms")
            variant_result = {"seconds_total": sum(r["seconds"] for r in rows_by_id.values()),
                              "unscored_boxes": sum(p["score"] is None for r in rows_by_id.values()
                                                    for p in r["predictions"]), "scopes": {}}
            for scope, ids in scopes.items():
                scope_result = {}
                for policy in policies:
                    preds = {i: select_predictions(rows_by_id[i]["predictions"], policy) for i in ids}
                    scope_result[policy] = {"coco": coco_metrics(ids, images, preds, references),
                                            "iou50": operating_metrics(ids, preds, references, 0.5),
                                            "iou75": operating_metrics(ids, preds, references, 0.75)}
                    if teacher == "dino" and scope in {"full", "pilot"}:
                        scope_result[policy]["threshold_sweep_iou50"] = {
                            str(t): operating_metrics(ids, {i: select_predictions(rows_by_id[i]["predictions"], policy, t)
                                                            for i in ids}, references, 0.5)
                            for t in (0.1, 0.2, 0.25, 0.35, 0.45, 0.55)
                        }
                variant_result["scopes"][scope] = scope_result
            if variant in {"caries", "visual"}:
                variant_result["pilot_tuned"] = {
                    policy: tune_on_pilot(pilot, all_ids - pilot, rows_by_id, references, policy)
                    for policy in ("query_all", "nms")
                }
            run["variants"][variant] = variant_result
        report["runs"][teacher] = run
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved metrics to {args.output}")


if __name__ == "__main__":
    main()
