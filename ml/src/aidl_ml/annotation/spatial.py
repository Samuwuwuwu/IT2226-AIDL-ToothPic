"""Geometry for image-only crops and mapping detections back to source pixels."""

from __future__ import annotations

import math
from collections.abc import Iterable

from aidl_ml.annotation.evaluation import box_iou
from aidl_ml.annotation.schemas import Box, clip_xyxy


def tiles(size: tuple[int, int]) -> list[tuple[int, int, int, int]]:
    """Four overlapping tiles, each 60% of the image width and height."""
    width, height = size
    if width < 1 or height < 1:
        raise ValueError("Image dimensions must be positive")
    w, h = max(1, math.ceil(width * 0.6)), max(1, math.ceil(height * 0.6))
    return [(x, y, x + w, y + h) for y in (0, height - h) for x in (0, width - w)]


def region_halves(bounds: tuple[int, int, int, int]) -> list[tuple[int, int, int, int]]:
    """Split the long axis of an anatomy crop into two overlapping 60% crops."""
    x1, y1, x2, y2 = bounds
    width, height = x2 - x1, y2 - y1
    if width < 1 or height < 1:
        raise ValueError("Region dimensions must be positive")
    if width >= height:
        w = math.ceil(width * 0.6)
        return [(x1, y1, x1 + w, y2), (x2 - w, y1, x2, y2)]
    h = math.ceil(height * 0.6)
    return [(x1, y1, x2, y1 + h), (x1, y2 - h, x2, y2)]


def suppress(predictions: Iterable[dict], threshold: float = 0.5, limit: int = 100) -> list[dict]:
    """Score-ordered class-agnostic NMS, with a maximum number of retained boxes."""
    if not 0 <= threshold <= 1 or limit < 1:
        raise ValueError("Invalid NMS parameters")
    ranked = sorted(predictions, key=lambda p: p.get("score") or 0.0, reverse=True)
    kept = []
    for p in ranked:
        if all(box_iou(p["box"], q["box"]) <= threshold for q in kept):
            kept.append(p)
            if len(kept) == limit:
                break
    return kept


def anatomy_regions(predictions: Iterable[dict], size: tuple[int, int], threshold: float, limit: int,
                    padding: float = 0.2) -> list[dict]:
    """Make padded crops from mouth or tooth proposals without disease references."""
    if padding < 0:
        raise ValueError("Padding must be nonnegative")
    width, height = size
    regions = []
    eligible = (p for p in predictions if (p.get("score") or 0.0) >= threshold)
    for p in suppress(eligible, limit=limit):
        x1, y1, x2, y2 = p["box"]
        dx, dy = (x2 - x1) * padding, (y2 - y1) * padding
        box = clip_xyxy((math.floor(x1 - dx), math.floor(y1 - dy),
                         math.ceil(x2 + dx), math.ceil(y2 + dy)), width, height)
        if box:
            regions.append({"bounds": [int(v) for v in box], "score": p.get("score")})
    return regions


def source_box(box: Box, bounds: tuple[int, int, int, int]) -> Box | None:
    """Clip a crop-local box and translate it into the original image."""
    x1, y1, x2, y2 = bounds
    clipped = clip_xyxy(box, x2 - x1, y2 - y1)
    if clipped is None:
        return None
    a, b, c, d = clipped
    return a + x1, b + y1, c + x1, d + y1
