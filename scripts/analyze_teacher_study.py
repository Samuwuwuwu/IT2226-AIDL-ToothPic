"""Summarize proposal geometry and weak image-label agreement for local studies."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

from aidl_ml.annotation.evaluation import box_iou, distribution
from aidl_ml.annotation.schemas import FINDING_CLASSES, load_annotations
from aidl_ml.dataset_screen import compute_dhash, hamming_distance
from aidl_ml.datasets.manifest import ImageStore


def summarize_run(path: Path) -> dict:
    images = load_annotations(path)
    by_label: dict[str, dict] = {}
    counts: Counter[str] = Counter()
    areas, scores, matching_scores, other_scores = [], [], [], []
    top_labels: dict[str, Counter[str]] = {}
    has_scores = False
    overlap_same, overlap_cross = 0, 0
    for image in images:
        label = image.original_label or "unlabelled"
        group = by_label.setdefault(label, {
            "images": 0, "processed": 0, "skipped": 0, "with_proposals": 0,
            "label_hit_images": 0, "proposals": 0, "predicted_classes": Counter(),
        })
        group["images"] += 1
        if image.skipped_reason:
            group["skipped"] += 1
            continue
        group["processed"] += 1
        findings = [f for f in image.findings if f.status != "rejected"]
        group["with_proposals"] += bool(findings)
        group["proposals"] += len(findings)
        group["label_hit_images"] += any(f.finding_class == label for f in findings)
        scored = [f for f in findings if f.confidence is not None]
        has_scores |= bool(scored)
        if label in FINDING_CLASSES:
            best = max(scored, key=lambda f: f.confidence, default=None)
            top_labels.setdefault(label, Counter())[best.finding_class if best else "no_proposal"] += 1
        for finding in findings:
            counts[finding.finding_class] += 1
            group["predicted_classes"][finding.finding_class] += 1
            x1, y1, x2, y2 = finding.box
            areas.append((x2 - x1) * (y2 - y1) / (image.width * image.height))
            if finding.confidence is not None:
                scores.append(finding.confidence)
                (matching_scores if finding.finding_class == label else other_scores).append(finding.confidence)
        same, cross = False, False
        for first, second in combinations(findings, 2):
            if box_iou(first.box, second.box) >= 0.5:
                if first.finding_class == second.finding_class:
                    same = True
                else:
                    cross = True
        overlap_same += same
        overlap_cross += cross
    lesion_groups = [g for name, g in by_label.items() if name in FINDING_CLASSES]
    eligible = sum(g["processed"] for g in lesion_groups)
    hits = sum(g["label_hit_images"] for g in lesion_groups)
    top_count = sum(sum(group.values()) for group in top_labels.values())
    top_correct = sum(group[name] for name, group in top_labels.items())
    summary_path = path.parent / "summary.json"
    runtime = {}
    if summary_path.exists():
        source = json.loads(summary_path.read_text(encoding="utf-8"))
        runtime = {k: source.get(k) for k in (
            "elapsed_seconds", "model_load_seconds", "gpu_memory", "filtered_predictions",
        )}
    raw_summary = None
    raw_path = path.parent / "raw_predictions.json"
    if raw_path.exists():
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        dimensions = {im.image_id: (im.width, im.height) for im in images}
        raw_areas = []
        for item in raw:
            box = item.get("box")
            if box is not None and item["image_id"] in dimensions:
                width, height = dimensions[item["image_id"]]
                raw_areas.append((box[2] - box[0]) * (box[3] - box[1]) / (width * height))
        raw_summary = {
            "predictions": len(raw), "mapped_phrases": sum(x["canonical_class"] is not None for x in raw),
            "unique_phrases": len({x["phrase"] for x in raw}),
            "box_area_fraction": distribution(raw_areas),
            "boxes_covering_at_least_half_image": sum(a >= 0.5 for a in raw_areas),
        }
    return {
        "images": len(images), "processed": sum(g["processed"] for g in by_label.values()),
        "proposals": sum(counts.values()), "proposals_by_class": dict(counts),
        "weak_label_hits": hits, "weak_label_eligible_images": eligible,
        "weak_label_hit_fraction": hits / eligible if eligible else None,
        "top_scored_weak_label": ({
            "eligible_images": top_count, "matching_images": top_correct,
            "no_scored_proposal": sum(group["no_proposal"] for group in top_labels.values()),
            "confusion": {k: dict(v) for k, v in sorted(top_labels.items())},
        } if has_scores else None),
        "box_area_fraction": distribution(areas),
        "boxes_covering_at_least_half_image": sum(a >= 0.5 for a in areas),
        "boxes_covering_at_least_80_percent": sum(a >= 0.8 for a in areas),
        "images_with_same_class_iou_at_least_0_5": overlap_same,
        "images_with_cross_class_iou_at_least_0_5": overlap_cross,
        "confidence": distribution(scores),
        "confidence_when_class_matches_image_label": distribution(matching_scores),
        "confidence_when_class_differs_from_image_label": distribution(other_scores),
        "by_original_label": {k: {**v, "predicted_classes": dict(v["predicted_classes"])}
                              for k, v in sorted(by_label.items())},
        "runtime": runtime, "raw_predictions": raw_summary,
    }


def duplicate_candidates(path: Path, images: Path, threshold: int) -> list[dict]:
    records = sorted(load_annotations(path), key=lambda r: (r.original_label or "", r.relative_path))
    variants = []
    with ImageStore(images) as store:
        for record in records:
            with store.open(record.relative_path) as handle:
                digest = hashlib.sha256()
                for chunk in iter(lambda: handle.read(65536), b""):
                    digest.update(chunk)
            with store.image(record.relative_path) as image:
                transforms = [image, *(image.transpose(t) for t in Image.Transpose)]
                hashes = [compute_dhash(im) for im in transforms]
                for transformed in transforms[1:]:
                    transformed.close()
            variants.append((digest.hexdigest(), hashes))
    matches = []
    for i, j in combinations(range(len(records)), 2):
        exact = variants[i][0] == variants[j][0]
        distance = min(hamming_distance(variants[i][1][0], h) for h in variants[j][1])
        if exact or distance <= threshold:
            matches.append({"review_numbers": [i + 1, j + 1], "exact": exact, "dhash_distance": distance,
                            "labels": [records[i].original_label, records[j].original_label]})
    return matches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, metavar="NAME=ANNOTATIONS_JSON")
    parser.add_argument("--images", type=Path, help="Check duplicate candidates within the first run")
    parser.add_argument("--dhash-threshold", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.dhash_threshold <= 64:
        parser.error("dHash threshold must be between 0 and 64")
    if args.output.exists():
        parser.error("Output already exists")
    results = {}
    paths = []
    reference_images = None
    for run in args.run:
        name, sep, filename = run.partition("=")
        if not sep or not name or name in results:
            parser.error("Each run needs a unique NAME=ANNOTATIONS_JSON")
        path = Path(filename)
        images = {im.image_id: (im.width, im.height, im.original_label)
                  for im in load_annotations(path)}
        if reference_images is None:
            reference_images = images
        elif images != reference_images:
            parser.error("All runs must contain the same image IDs, dimensions and original labels")
        paths.append(path)
        results[name] = summarize_run(path)
    report = {
        "runs": results,
        "notes": [
            "Image labels are weak, single-label references and do not verify box location.",
            "Label hits are reported for processed images with a supported finding label.",
            "Top-scored agreement uses the highest scored mapped box and counts abstentions as misses.",
            "Box area and overlap describe geometry and do not establish correctness.",
            "dHash matches are candidates for review, not confirmed duplicates.",
        ],
    }
    if args.images:
        report["duplicate_candidates"] = duplicate_candidates(paths[0], args.images, args.dhash_threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, result in results.items():
        print(name, "processed", result["processed"], "boxes", result["proposals"],
              "weak hits", f'{result["weak_label_hits"]}/{result["weak_label_eligible_images"]}',
              "large boxes", result["boxes_covering_at_least_half_image"])


if __name__ == "__main__":
    main()
