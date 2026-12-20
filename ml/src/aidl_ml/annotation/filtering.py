"""Convert teacher phrases and pixel boxes into canonical proposals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from aidl_ml.annotation.prompts import Labels
from aidl_ml.annotation.schemas import Finding, clip_xyxy


@dataclass
class Prediction:
    phrase: str
    box: Any
    confidence: float | None = None


def filter_predictions(
    predictions: list[Prediction], labels: Labels, width: int, height: int
) -> tuple[list[Finding], dict[str, int]]:
    findings: list[Finding] = []
    counts = {"unknown_phrase": 0, "invalid_box_or_score": 0}
    for prediction in predictions:
        label = labels.resolve(prediction.phrase)
        if label is None:
            counts["unknown_phrase"] += 1
            continue
        box = clip_xyxy(prediction.box, width, height)
        if box is None:
            counts["invalid_box_or_score"] += 1
            continue
        try:
            finding = Finding(label, box, prediction.confidence, phrase=prediction.phrase)
        except (ValueError, TypeError):
            counts["invalid_box_or_score"] += 1
            continue
        # Multiple synonymous prompts may return the same box. Only remove exact duplicates.
        if not any(f.finding_class == label and f.box == box for f in findings):
            findings.append(finding)
    return findings, counts
