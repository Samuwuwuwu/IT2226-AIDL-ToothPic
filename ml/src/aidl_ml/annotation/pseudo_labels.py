"""Conservative, configurable pseudo-label selection. No source labels are consulted."""

from __future__ import annotations

import math
from collections import Counter

from PIL import ImageEnhance, ImageOps

CLASSES = {"caries", "calculus", "mouth_ulcer", "tooth_discoloration"}


def validate_policy(p):
    if p["version"] != 1 or set(p["class_thresholds"]) != CLASSES:
        raise ValueError("Policy must specify version 1 and all four finding thresholds")
    if any(not 0.10 <= v <= 1 for v in p["class_thresholds"].values()):
        raise ValueError("Class thresholds must be between 0.10 and 1")
    for key in ("min_area_fraction", "max_area_fraction", "duplicate_iou", "consistency_iou", "uncertainty_margin"):
        if not 0 <= p[key] <= 1:
            raise ValueError(f"Invalid {key}")
    if (p["min_area_fraction"] >= p["max_area_fraction"] or p["min_side_pixels"] <= 0
            or p["max_aspect_ratio"] < 1 or p["brightness_factor"] <= 0 or p["contrast_factor"] <= 0):
        raise ValueError("Invalid geometry or augmentation policy")
    if not set(p["allowed_qwen_status"]) <= {"usable", "limited", "unusable", "uncertain"}:
        raise ValueError("Invalid Qwen status policy")
    from aidl_ml.annotation.teacher_run import encoded
    encoded(p)  # Reject non-finite numbers.
    return p


def iou(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda x: (x[2] - x[0]) * (x[3] - x[1])
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0


def geometry_ok(box, width, height, policy):
    try:
        x1, y1, x2, y2 = box
        if not all(math.isfinite(v) for v in box) or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            return False
        w, h = x2 - x1, y2 - y1
        return (min(w, h) >= policy["min_side_pixels"] and max(w / h, h / w) <= policy["max_aspect_ratio"]
                and policy["min_area_fraction"] <= w * h / (width * height) <= policy["max_area_fraction"])
    except (TypeError, ValueError, ZeroDivisionError):
        return False


def uncertain_indices(boxes, width, height, policy):
    selected = []
    for i, b in enumerate(boxes):
        threshold = policy["class_thresholds"].get(b["canonical_class"])
        if (threshold is not None and geometry_ok(b["box"], width, height, policy)
                and abs(b["score"] - threshold) <= policy["uncertainty_margin"]):
            selected.append(i)
    return selected


def augment_predictions(image, predictor, policy):
    with ImageOps.mirror(image) as flipped:
        flip = predictor(flipped)
    with ImageEnhance.Brightness(image).enhance(policy["brightness_factor"]) as bright:
        with ImageEnhance.Contrast(bright).enhance(policy["contrast_factor"]) as lit:
            light = predictor(lit)
    mapped = [{**b, "box": [image.width - b["box"][2], b["box"][1],
                             image.width - b["box"][0], b["box"][3]]} for b in flip]
    return {"performed": True, "flip": mapped, "lighting": light}


def consistency_matches(boxes, augmented, indices, width, height, policy):
    matches = {i: {} for i in indices}
    for transform in ("flip", "lighting"):
        candidates = augmented.get(transform, [])
        pairs = []
        for i in indices:
            for j, b in enumerate(candidates):
                if (boxes[i]["canonical_class"] == b["canonical_class"]
                        and geometry_ok(b["box"], width, height, policy)):
                    overlap = iou(boxes[i]["box"], b["box"])
                    if overlap >= policy["consistency_iou"]:
                        pairs.append((-overlap, i, j))
        used_i, used_j = set(), set()
        for negative, i, j in sorted(pairs):
            if i not in used_i and j not in used_j:
                matches[i][transform] = -negative
                used_i.add(i)
                used_j.add(j)
    return matches


def select_labels(boxes, media, augmented, width, height, policy):
    uncertain = set(uncertain_indices(boxes, width, height, policy))
    matches = consistency_matches(boxes, augmented, sorted(uncertain), width, height, policy)
    media_ok = (media["status"] in policy["allowed_qwen_status"]
                and not set(media["issues"]) & set(policy["blocked_media_issues"]))
    decisions = []
    accepted = []
    for i in sorted(range(len(boxes)), key=lambda n: (-boxes[n]["score"], n)):
        b = boxes[i]
        reasons = []
        threshold = policy["class_thresholds"].get(b["canonical_class"])
        if not media_ok:
            reasons.append("media_screen")
        if threshold is None or b["score"] < threshold:
            reasons.append("below_class_threshold")
        if not geometry_ok(b["box"], width, height, policy):
            reasons.append("invalid_geometry")
        if i in uncertain and set(matches[i]) != {"flip", "lighting"}:
            reasons.append("consistency_failed")
        if not reasons and any(a["canonical_class"] == b["canonical_class"]
                               and iou(a["box"], b["box"]) >= policy["duplicate_iou"] for a in accepted):
            reasons.append("duplicate")
        if not reasons:
            accepted.append(b)
        decisions.append({"proposal_index": i, "accepted": not reasons, "reasons": reasons,
                          "consistency_iou": matches.get(i), "consistency_required": i in uncertain})
    return sorted(decisions, key=lambda d: d["proposal_index"])


def acceptance_summary(joined):
    classes = {c: Counter() for c in sorted(CLASSES)}
    reasons = Counter()
    images = 0
    for row in joined:
        images += any(d["accepted"] for d in row["pseudo_decisions"])
        for d in row["pseudo_decisions"]:
            c = row["toothvlm"]["result"][d["proposal_index"]]["canonical_class"]
            classes[c]["raw"] += 1
            classes[c]["accepted" if d["accepted"] else "rejected"] += 1
            reasons.update(d["reasons"])
    return {"images": len(joined), "images_with_pseudo_labels": images, "by_class": classes,
            "rejection_reasons": reasons, "note": "Acceptance statistics are heuristic, not measured accuracy."}
