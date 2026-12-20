"""Evaluate reference-site coverage by larger detection boxes."""

from __future__ import annotations

import statistics
from collections import Counter


def reference_overlap(prediction, reference, mode):
    """Test a reference center or the fraction of its area inside a prediction."""
    x1, y1, x2, y2 = prediction
    a1, b1, a2, b2 = reference
    if mode == "center":
        return x1 <= (a1 + a2) / 2 <= x2 and y1 <= (b1 + b2) / 2 <= y2
    thresholds = {"iog25": 0.25, "iog50": 0.5, "iog75": 0.75}
    if mode not in thresholds:
        raise ValueError(f"Unknown coverage mode {mode}")
    area = (a2 - a1) * (b2 - b1)
    if area <= 0:
        return False
    intersection = max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
    return intersection / area >= thresholds[mode]


def prepare_coverage(predictions, positive, negative, mode):
    """Cache reference hits for score-threshold sweeps on one image."""
    def mask(box, references):
        return sum(1 << i for i, ref in enumerate(references) if reference_overlap(box, ref["box"], mode))

    return {"positive": len(positive), "negative": len(negative),
            "grades": [ref["grade"] for ref in positive],
            "predictions": [{"score": p["score"], "positive": mask(p["box"], positive),
                             "negative": mask(p["box"], negative), "box": p["box"]}
                            for p in predictions]}


def maximum_matches(masks):
    """Maximum one-to-one matching between prediction boxes and positive references."""
    owners = {}

    def augment(prediction, seen):
        candidates = masks[prediction]
        while candidates:
            bit = candidates & -candidates
            candidates ^= bit
            if bit in seen:
                continue
            seen.add(bit)
            if bit not in owners or augment(owners[bit], seen):
                owners[bit] = prediction
                return True
        return False

    return sum(augment(i, set()) for i in range(len(masks)))


def coverage_metrics(ids, prepared, threshold, *, detailed=True):
    """Count covered references and hit predictions, allowing one box to cover several sites."""
    positive = negative = positive_hits = negative_hits = predictions = hit_predictions = 0
    one_to_one = negative_only = mixed = unknown = multi = 0
    image_tp = image_fp = image_fn = image_tn = 0
    grades, grade_hits, areas = Counter(), Counter(), []
    for image_id in ids:
        image = prepared[image_id]
        positive += image["positive"]
        negative += image["negative"]
        positive_mask = negative_mask = 0
        masks = []
        has_prediction = False
        for pred in image["predictions"]:
            if pred["score"] < threshold:
                continue
            has_prediction = True
            p, n = pred["positive"], pred["negative"]
            predictions += 1
            hit_predictions += bool(p)
            positive_mask |= p
            negative_mask |= n
            if detailed:
                masks.append(p)
                negative_only += bool(n and not p)
                mixed += bool(n and p)
                unknown += bool(not n and not p)
                multi += p.bit_count() > 1
                x1, y1, x2, y2 = pred["box"]
                width, height = image["size"]
                areas.append((x2 - x1) * (y2 - y1) / (width * height))
        positive_hits += positive_mask.bit_count()
        negative_hits += negative_mask.bit_count()
        if detailed:
            if image["positive"]:
                image_tp += has_prediction
                image_fn += not has_prediction
            else:
                image_fp += has_prediction
                image_tn += not has_prediction
            one_to_one += maximum_matches(masks)
            grades.update(image["grades"])
            grade_hits.update(grade for i, grade in enumerate(image["grades"]) if positive_mask & (1 << i))
    precision = hit_predictions / predictions if predictions else 0.0
    recall = positive_hits / positive if positive else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    result = {"hit_precision": precision, "coverage_recall": recall, "coverage_f1": f1}
    if detailed:
        match_p = one_to_one / predictions if predictions else 0.0
        match_r = one_to_one / positive if positive else 0.0
        result.update({"positive_references": positive, "covered_positive": positive_hits,
                       "negative_references": negative, "covered_negative": negative_hits,
                       "negative_specificity": 1 - negative_hits / negative if negative else None,
                       "predictions": predictions, "hit_predictions": hit_predictions,
                       "negative_only_predictions": negative_only, "mixed_predictions": mixed,
                       "unmatched_to_any_reference": unknown, "multi_positive_predictions": multi,
                       "image_presence": {"tp": image_tp, "fp": image_fp, "fn": image_fn, "tn": image_tn,
                                          "specificity": image_tn / (image_tn + image_fp) if image_tn + image_fp else None},
                       "one_to_one": {"tp": one_to_one, "fp": predictions - one_to_one,
                                      "fn": positive - one_to_one, "precision": match_p, "recall": match_r,
                                      "f1": 2 * match_p * match_r / (match_p + match_r) if match_p + match_r else 0.0},
                       "coverage_by_grade": {g: grade_hits[g] / n for g, n in sorted(grades.items())},
                       "median_prediction_image_fraction": statistics.median(areas) if areas else None})
    return result
