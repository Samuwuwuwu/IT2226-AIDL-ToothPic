"""COCO interchange with explicit category mapping and annotation provenance."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path, PurePosixPath
from typing import Any

from aidl_ml.annotation.prompts import Labels
from aidl_ml.annotation.schemas import (
    Finding,
    ImageRecord,
    clip_xyxy,
    xywh_to_xyxy,
    xyxy_to_xywh,
)
from aidl_ml.dataset_screen import resolve_canonical_label
from aidl_ml.datasets.manifest import (
    SPLITS,
    image_identifier,
    infer_split,
    safe_relative,
)


def import_coco(
    path: Path, source: str, labels: Labels, category_map: dict[str, str | None],
    *, split: str | None = None, accept_imported: bool = False,
) -> list[ImageRecord]:
    data = json.loads(path.read_text(encoding="utf-8"))
    categories: dict[int, tuple[str, str | None]] = {}
    for category in data["categories"]:
        name = category["name"]
        if name in category_map:
            target = category_map[name]
        else:
            target = labels.resolve(name)
            if target is None:
                raise ValueError(f"Unmapped COCO category {name!r}; map it explicitly or to null")
        if target is not None and target not in labels.names:
            raise ValueError(f"Invalid target class for {name!r}: {target}")
        if category["id"] in categories:
            raise ValueError("Duplicate COCO category ID")
        categories[category["id"]] = (name, target)
    by_id: dict[int, ImageRecord] = {}
    if split is not None and split not in SPLITS:
        raise ValueError(f"Unknown source split: {split}")
    for image in data["images"]:
        name = safe_relative(image["file_name"])
        if image["id"] in by_id:
            raise ValueError("Duplicate COCO image ID")
        declared = image.get("source_split") or image.get("split")
        if declared is not None and declared not in SPLITS:
            raise ValueError(f"Unknown COCO source split: {declared}")
        splits = {
            value for value in (
                SPLITS.get(split), SPLITS.get(declared), infer_split(PurePosixPath(name).parts[:-1])
            ) if value is not None
        }
        if len(splits) > 1:
            raise ValueError(f"Conflicting COCO source splits for {name}")
        raw_label = image.get("source_label") or image.get("original_label") or image.get("label")
        if raw_label is not None and not isinstance(raw_label, str):
            raise ValueError(f"Invalid image-level label for {name}")
        canonical_label = resolve_canonical_label(raw_label) if raw_label else None
        by_id[image["id"]] = ImageRecord(
            image_identifier(source, name), name, source, next(iter(splits), None), canonical_label,
            int(image["width"]), int(image["height"]), review_complete=accept_imported,
            source_label=raw_label,
        )
    if len({r.image_id for r in by_id.values()}) != len(by_id):
        raise ValueError("Duplicate COCO image filename")
    for annotation in data["annotations"]:
        if annotation["image_id"] not in by_id or annotation["category_id"] not in categories:
            raise ValueError("COCO annotation refers to an unknown image or category")
        phrase, target = categories[annotation["category_id"]]
        if target is None:
            continue
        image = by_id[annotation["image_id"]]
        try:
            box = clip_xyxy(xywh_to_xyxy(annotation["bbox"]), image.width, image.height)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError("Invalid COCO bounding box") from exc
        if box is None:
            raise ValueError("Invalid COCO bounding box")
        image.findings.append(Finding(
            target, box, status="accepted" if accept_imported else "proposed",
            origin="imported", phrase=phrase,
        ))
    return list(by_id.values())


def export_coco(path: Path, images: list[ImageRecord], labels: Labels, *, reviewed_only: bool = False) -> None:
    category_ids = {name: i + 1 for i, name in enumerate(labels.names)}
    result: dict[str, Any] = {
        "info": {"description": "ToothPic annotation export; inspect annotation status before use"},
        "images": [], "annotations": [],
        "categories": [{"id": i, "name": name} for name, i in category_ids.items()],
    }
    for index, image in enumerate(images, 1):
        findings = [
            f for f in image.findings
            if f.status in ({"accepted", "corrected"} if reviewed_only else {"proposed", "accepted", "corrected"})
        ]
        # Only an explicitly completed review can establish a negative example.
        if reviewed_only and not image.review_complete:
            continue
        result["images"].append({
            "id": index, "file_name": image.relative_path, "width": image.width,
            "height": image.height, "toothpic_id": image.image_id,
            "dataset_source": image.dataset_source, "source_split": image.source_split,
            "original_label": image.original_label, "source_label": image.source_label,
            "teacher": asdict(image.teacher) if image.teacher else None,
            "review_complete": image.review_complete, "skipped_reason": image.skipped_reason,
        })
        for finding in findings:
            x, y, w, h = xyxy_to_xywh(finding.box)
            result["annotations"].append({
                "id": len(result["annotations"]) + 1, "image_id": index,
                "category_id": category_ids[finding.finding_class],
                "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0,
                "attributes": {
                    "status": finding.status, "origin": finding.origin,
                    "confidence": finding.confidence, "phrase": finding.phrase,
                },
            })
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
