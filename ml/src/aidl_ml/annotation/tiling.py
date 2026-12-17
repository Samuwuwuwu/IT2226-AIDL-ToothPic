"""Coordinate helpers for a controlled overlapping-crop experiment."""

from __future__ import annotations

from dataclasses import replace
from math import ceil

from aidl_ml.annotation.evaluation import box_iou
from aidl_ml.annotation.schemas import Finding


def corner_tiles(width: int, height: int, fraction: float) -> list[tuple[int, int, int, int]]:
    if width <= 0 or height <= 0 or not 0.5 <= fraction <= 1:
        raise ValueError("Image dimensions must be positive and tile fraction must be in [0.5, 1]")
    tw, th = ceil(width * fraction), ceil(height * fraction)
    return list(dict.fromkeys((x, y, x + tw, y + th)
                              for y in (0, height - th) for x in (0, width - tw)))


def offset_finding(finding: Finding, x: int, y: int) -> Finding:
    x1, y1, x2, y2 = finding.box
    return replace(finding, box=(x1 + x, y1 + y, x2 + x, y2 + y))


def suppress_overlaps(findings: list[Finding], iou_threshold: float) -> list[Finding]:
    """Apply class-wise greedy non-maximum suppression in score order."""
    if not 0 < iou_threshold <= 1:
        raise ValueError("NMS IoU must be greater than 0 and at most 1")
    retained: list[Finding] = []
    for finding in sorted(findings, key=lambda f: f.confidence if f.confidence is not None else -1,
                          reverse=True):
        if not any(other.finding_class == finding.finding_class
                   and box_iou(other.box, finding.box) >= iou_threshold for other in retained):
            retained.append(finding)
    return retained
