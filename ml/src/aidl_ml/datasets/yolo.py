"""Export reviewed boxes in Ultralytics detection format."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from aidl_ml.annotation.prompts import Labels
from aidl_ml.annotation.schemas import ImageRecord
from aidl_ml.datasets.manifest import SPLITS, ImageStore


def export_yolo(
    output: Path, images: list[ImageRecord], labels: Labels, store: ImageStore,
    *, include_proposed: bool = False,
) -> dict[str, int]:
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    class_ids = {name: i for i, name in enumerate(labels.names)}
    statuses = {"accepted", "corrected"} | ({"proposed"} if include_proposed else set())
    manifest = []
    counts: dict[str, int] = {}
    for image in images:
        findings = [f for f in image.findings if f.status in statuses]
        if not include_proposed and not image.review_complete:
            continue
        if not findings and not image.review_complete:
            continue
        split = image.source_split or "unspecified"
        if split not in {*SPLITS.values(), "unspecified"}:
            raise ValueError(f"Unsupported split for YOLO export: {split}")
        image_dir, label_dir = output / "images" / split, output / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        filename = image.image_id + ".png"
        # Strip orientation metadata so image readers use the same stored raster
        # that the teacher saw. Keep the source file unchanged.
        with store.image(image.relative_path) as raster:
            if raster.size != (image.width, image.height):
                raise ValueError(f"Image dimensions differ from annotation: {image.relative_path}")
            with Image.new("RGB", raster.size) as clean:
                clean.paste(raster)
                clean.save(image_dir / filename, format="PNG")
        rows = []
        for finding in findings:
            x1, y1, x2, y2 = finding.box
            rows.append(
                f"{class_ids[finding.finding_class]} "
                f"{(x1 + x2) / (2 * image.width):.8f} {(y1 + y2) / (2 * image.height):.8f} "
                f"{(x2 - x1) / image.width:.8f} {(y2 - y1) / image.height:.8f}"
            )
        (label_dir / (image.image_id + ".txt")).write_text(
            "\n".join(rows) + ("\n" if rows else ""), encoding="utf-8"
        )
        manifest.append({
            "image_id": image.image_id, "source": image.dataset_source,
            "relative_path": image.relative_path, "source_split": image.source_split,
            "exported_image": f"images/{split}/{filename}",
        })
        counts[split] = counts.get(split, 0) + 1
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if counts.get("train") and counts.get("val"):
        import yaml
        config = {"path": str(output.resolve()), "train": "images/train", "val": "images/val",
                  "names": labels.names}
        if counts.get("test"):
            config["test"] = "images/test"
        (output / "dataset.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return counts
