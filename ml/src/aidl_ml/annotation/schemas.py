"""Versioned, pixel-space annotation records. Scores are model outputs, not accuracy."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from aidl_ml.dataset_screen import CANONICAL_CLASSES

FINDING_CLASSES = tuple(c for c in CANONICAL_CLASSES if c not in {"normal", "hypodontia"})
STATUSES = {"proposed", "accepted", "rejected", "corrected"}
ORIGINS = {"imported", "teacher-generated", "human-reviewed"}
SCHEMA_VERSION = 1
Box = tuple[float, float, float, float]


def clip_xyxy(box: Any, width: int, height: int) -> Box | None:
    """Clip a finite pixel xyxy box to the image. Return None for invalid boxes."""
    try:
        x1, y1, x2, y2 = (float(v) for v in box)
    except (TypeError, ValueError, OverflowError):
        return None
    if width <= 0 or height <= 0 or not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None
    x1, x2 = max(0.0, min(x1, width)), max(0.0, min(x2, width))
    y1, y2 = max(0.0, min(y1, height)), max(0.0, min(y2, height))
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def xywh_to_xyxy(box: Any) -> Box:
    x, y, w, h = (float(v) for v in box)
    return x, y, x + w, y + h


def xyxy_to_xywh(box: Box) -> Box:
    x1, y1, x2, y2 = box
    return x1, y1, x2 - x1, y2 - y1


@dataclass
class Finding:
    finding_class: str
    box: Box
    confidence: float | None = None
    status: str = "proposed"
    origin: str = "teacher-generated"
    phrase: str | None = None

    def __post_init__(self) -> None:
        if self.finding_class not in FINDING_CLASSES:
            raise ValueError(f"Unsupported finding class: {self.finding_class}")
        if self.status not in STATUSES or self.origin not in ORIGINS:
            raise ValueError("Invalid annotation status or origin")
        self.box = tuple(float(v) for v in self.box)
        if len(self.box) != 4 or not all(math.isfinite(v) for v in self.box):
            raise ValueError("A box must contain four finite coordinates")
        if self.box[2] <= self.box[0] or self.box[3] <= self.box[1]:
            raise ValueError("A box must have positive area")
        if self.confidence is not None and (
            not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1
        ):
            raise ValueError("Confidence must be between 0 and 1, or null")


@dataclass
class TeacherRun:
    model_id: str
    requested_revision: str
    resolved_revision: str | None
    mode: str
    prompts: list[str]
    configuration: dict[str, Any]


@dataclass
class ImageRecord:
    image_id: str
    relative_path: str
    dataset_source: str
    source_split: str | None
    original_label: str | None
    width: int
    height: int
    teacher: TeacherRun | None = None
    findings: list[Finding] = field(default_factory=list)
    skipped_reason: str | None = None
    review_complete: bool = False
    source_label: str | None = None

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", self.image_id):
            raise ValueError("Image identifier must contain only letters, digits, underscores or hyphens")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Image dimensions must be positive")
        if self.review_complete and any(f.status == "proposed" for f in self.findings):
            raise ValueError("A completed review cannot contain proposed findings")
        for finding in self.findings:
            if clip_xyxy(finding.box, self.width, self.height) != finding.box:
                raise ValueError("Finding box is outside the image")


def save_annotations(path: Path, images: list[ImageRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"schema_version": SCHEMA_VERSION, "images": [asdict(image) for image in images]}
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_annotations(path: Path) -> list[ImageRecord]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported annotation schema version")
    images = []
    for row in data["images"]:
        row = dict(row)
        row["findings"] = [Finding(**finding) for finding in row.get("findings", [])]
        if row.get("teacher") is not None:
            row["teacher"] = TeacherRun(**row["teacher"])
        images.append(ImageRecord(**row))
    if len({image.image_id for image in images}) != len(images):
        raise ValueError("Duplicate image identifiers")
    return images
