"""Proposal summaries and one-to-one box matching against reviewed references."""

from __future__ import annotations

from collections import Counter, defaultdict
from statistics import median
from typing import Any

from aidl_ml.annotation.schemas import Box, Finding, ImageRecord


def box_iou(a: Box, b: Box) -> float:
    intersection = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def distribution(values: list[float]) -> dict[str, float | int] | None:
    if not values:
        return None
    ordered = sorted(values)

    def quantile(fraction: float) -> float:
        pos = (len(ordered) - 1) * fraction
        low = int(pos)
        return ordered[low] + (ordered[min(low + 1, len(ordered) - 1)] - ordered[low]) * (pos - low)

    return {"count": len(values), "min": ordered[0], "p25": quantile(0.25),
            "median": median(ordered), "p75": quantile(0.75), "max": ordered[-1]}


def summarize(images: list[ImageRecord]) -> dict[str, Any]:
    processed = [im for im in images if not im.skipped_reason]
    counts: Counter[str] = Counter()
    scores: dict[str, list[float]] = defaultdict(list)
    disagreements = []
    for image in processed:
        findings = [f for f in image.findings if f.status != "rejected"]
        for finding in findings:
            counts[finding.finding_class] += 1
            if finding.confidence is not None:
                scores[finding.finding_class].append(finding.confidence)
        other = sorted({f.finding_class for f in findings if f.finding_class != image.original_label})
        if image.original_label and other:
            disagreements.append({"image_id": image.image_id, "original_label": image.original_label,
                                  "other_predicted_classes": other})
    no_detections = sum(not im.findings for im in processed)
    return {
        "images": len(images), "processed_images": len(processed),
        "skipped_images": len(images) - len(processed),
        "no_detection_images": no_detections,
        "no_detection_percent": 100 * no_detections / len(processed) if processed else None,
        "detections_by_class": dict(sorted(counts.items())),
        "confidence_by_class": {name: distribution(values) for name, values in sorted(scores.items())},
        "confidence_all": distribution([s for values in scores.values() for s in values]),
        "label_disagreement_images": len(disagreements), "label_disagreements": disagreements,
        "note": "Image labels and model scores do not verify box correctness.",
    }


def match_findings(
    predictions: list[Finding], references: list[Finding], iou_threshold: float
) -> tuple[list[float], int, int]:
    """Greedily match same-class boxes in descending prediction score order."""
    if not 0 < iou_threshold <= 1:
        raise ValueError("IoU threshold must be greater than 0 and at most 1")
    remaining = set(range(len(references)))
    matches = []
    for pred in sorted(predictions, key=lambda f: f.confidence if f.confidence is not None else -1, reverse=True):
        candidates = [(box_iou(pred.box, references[i].box), i) for i in remaining
                      if references[i].finding_class == pred.finding_class]
        score, index = max(candidates, default=(0.0, -1))
        if score >= iou_threshold:
            matches.append(score)
            remaining.remove(index)
    return matches, len(predictions) - len(matches), len(remaining)


def compare(
    predictions: list[ImageRecord], other: list[ImageRecord], *, iou_threshold: float,
    reviewed_reference: bool = False,
) -> dict[str, Any]:
    other_by_id = {im.image_id: im for im in other}
    shared = 0
    matches: list[float] = []
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for image in predictions:
        ref = other_by_id.get(image.image_id)
        if ref is None or image.skipped_reason or ref.skipped_reason:
            continue
        if reviewed_reference and not ref.review_complete:
            continue
        if (image.width, image.height) != (ref.width, ref.height):
            raise ValueError(f"Dimension mismatch for {image.image_id}")
        shared += 1
        for name in sorted({f.finding_class for f in image.findings + ref.findings}):
            pred = [f for f in image.findings if f.finding_class == name and f.status != "rejected"]
            refs = [f for f in ref.findings if f.finding_class == name
                    and f.status in ({"accepted", "corrected"} if reviewed_reference
                                     else {"proposed", "accepted", "corrected"})]
            overlaps, unmatched_pred, unmatched_ref = match_findings(pred, refs, iou_threshold)
            matches.extend(overlaps)
            counts[name].update(matches=len(overlaps), unmatched_predictions=unmatched_pred,
                                unmatched_other=unmatched_ref)
    result: dict[str, Any] = {
        "comparison": "reviewed-reference" if reviewed_reference else "teacher-agreement",
        "iou_threshold": iou_threshold, "compared_images": shared,
        "prediction_images": len(predictions), "other_images": len(other),
        "matched_iou": distribution(matches),
        "by_class": {name: dict(count) for name, count in sorted(counts.items())},
    }
    if reviewed_reference:
        for count in counts.values():
            tp, fp, fn = count["matches"], count["unmatched_predictions"], count["unmatched_other"]
            count["precision"] = tp / (tp + fp) if tp + fp else None
            count["recall"] = tp / (tp + fn) if tp + fn else None
        result["by_class"] = {name: dict(count) for name, count in sorted(counts.items())}
        result["note"] = "Metrics use only explicitly completed reference images at the selected IoU."
    else:
        result["note"] = "Agreement between teachers is not accuracy."
    return result
