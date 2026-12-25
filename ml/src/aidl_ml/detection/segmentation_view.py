"""Build run-local YOLO-seg views without changing the locked V2 export."""

from __future__ import annotations

import hashlib
import json
import zipfile
from contextlib import contextmanager
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml


ARCHIVES = {
    "autooral": "Autooral.zip",
    "gingivitisseg": "GingivitisSeg.zip",
    "oraltrid": "OralTriD.zip",
}
SHAPE_KINDS = {"source_mask", "source_polygon"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _map_points_to_box(points: np.ndarray, box: list[float]) -> np.ndarray:
    """Preserve a source shape while making its extrema equal the locked V2 box."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    low, high = points.min(axis=0), points.max(axis=0)
    span = np.maximum(high - low, 1e-9)
    target_low = np.asarray(box[:2], dtype=np.float64)
    target_span = np.asarray(box[2:], dtype=np.float64) - target_low
    mapped = target_low + ((points - low) / span) * target_span
    return np.clip(mapped, 0.0, 1.0)


def _mask_components(raw: bytes) -> list[np.ndarray | None]:
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("Could not decode source mask")
    if image.ndim == 3:
        pixels = image[:, :, :3].max(axis=2)
    else:
        pixels = image
    threshold = 0 if int(pixels.max(initial=0)) <= 1 else 127
    binary = (pixels > threshold).astype(np.uint8)
    count, components, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    width, height = pixels.shape[1], pixels.shape[0]
    minimum = max(4, round(width * height * 0.00001))
    eligible = [index for index in range(1, count) if int(stats[index, cv2.CC_STAT_AREA]) >= minimum]
    output = []
    for component_index in eligible:
        component = (components == component_index).astype(np.uint8)
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            output.append(None)
            continue
        contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
        contour[:, 0] /= max(width - 1, 1)
        contour[:, 1] /= max(height - 1, 1)
        output.append(contour if len(contour) >= 3 else None)
    return output


def _labelme_polygons(raw: bytes) -> list[np.ndarray | None]:
    data = json.loads(raw.decode("utf8"))
    width, height = int(data["imageWidth"]), int(data["imageHeight"])
    shapes = [
        shape for shape in data.get("shapes", [])
        if shape.get("shape_type") == "polygon" and len(shape.get("points", [])) >= 3
    ]
    output = []
    for shape in shapes:
        points = np.asarray(shape["points"], dtype=np.float64)
        points[:, 0] /= max(width, 1)
        points[:, 1] /= max(height, 1)
        output.append(points)
    return output


def _row_shape_is_exact(row: dict, annotation: dict) -> bool:
    image_sha = row.get("sha256")
    if not image_sha:
        return False
    source = annotation.get("source")
    source_image = annotation.get("source_image")
    return any(
        member.get("source") == source
        and member.get("sha256") == image_sha
        and member.get("ref", {}).get("member") == source_image
        for member in row.get("members", [])
    )


def _rectangle(box: list[float]) -> np.ndarray:
    x1, y1, x2, y2 = map(float, box)
    return np.asarray(((x1, y1), (x2, y1), (x2, y2), (x1, y2)), dtype=np.float64)


def build_segmentation_view(source_root: Path, destination: Path, native_shapes: bool) -> dict:
    """Create a train/validation-only segmentation view; validation always uses box polygons."""
    source_root, destination = source_root.resolve(), destination.resolve()
    manifest_path = source_root / "manifest.jsonl"
    source_manifest_sha = file_sha256(manifest_path)
    mode = "native_train_shapes" if native_shapes else "rectangle_train_targets"
    metadata_path = destination / "view_metadata.json"
    if metadata_path.is_file():
        previous = json.loads(metadata_path.read_text(encoding="utf8"))
        if previous.get("source_manifest_sha256") != source_manifest_sha or previous.get("mode") != mode:
            raise ValueError(f"Existing segmentation view has different inputs: {destination}")
        return {
            **previous,
            "path": destination.as_posix(),
            "dataset_yaml_path": (destination / "dataset.yaml").as_posix(),
        }
    if destination.exists() and any(path.is_file() for path in destination.rglob("*")):
        raise FileExistsError(f"Refusing to reuse a non-empty segmentation view without metadata: {destination}")

    dataset = yaml.safe_load((source_root / "dataset.yaml").read_text(encoding="utf8"))
    provenance = json.loads((source_root / "provenance.json").read_text(encoding="utf8"))
    names = list(dataset["names"][:6])
    official_image_paths = {}
    for split, split_key in (("train", "train"), ("valid", "val")):
        list_path = Path(dataset[split_key])
        if not list_path.is_absolute():
            list_path = source_root / list_path
        official_image_paths[split] = {
            str(Path(line.strip()).resolve())
            for line in list_path.read_text(encoding="utf8").splitlines()
            if line.strip()
        }
    annotation_counts = Counter()
    eligible_counts = Counter()
    shape_failures = Counter()
    image_counts = Counter()
    label_index = {}
    zip_root = source_root.parents[1] / "external" / "research_candidates"
    readers = ({source: zipfile.ZipFile(zip_root / filename) for source, filename in ARCHIVES.items()}
               if native_shapes else {})
    mask_cache = {}
    polygon_cache = {}
    try:
        destination.mkdir(parents=True, exist_ok=True)
        for split, export_split in (("train", "train"), ("valid", "valid")):
            label_dir = destination / "labels" / split
            label_dir.mkdir(parents=True, exist_ok=True)
            for line in manifest_path.open(encoding="utf8"):
                row = json.loads(line)
                if row.get("status") != "accepted" or row.get("split") != export_split:
                    continue
                ident = row["image_id"]
                source_row = provenance.get(ident)
                if not source_row:
                    raise KeyError(f"Missing frozen V2 provenance for {ident}")
                image = Path(source_row["image_path"]).resolve()
                if not image.is_file():
                    raise FileNotFoundError(f"Missing V2 source image for {ident}: {image}")
                if source_row.get("split") != export_split:
                    raise ValueError(f"Manifest/provenance split mismatch for {ident}")
                if source_row.get("source_sha256") != row.get("sha256"):
                    raise ValueError(f"Manifest/provenance source hash mismatch for {ident}")
                image_key = str(image)
                if image_key not in official_image_paths[split]:
                    raise ValueError(f"V2 image is outside its frozen source split: {image}")
                if image.stem in label_index:
                    raise ValueError(f"Duplicate image stem in the frozen V2 split: {image.stem}")
                label_index[image.stem] = split
                image_counts[split] += 1
                lines = []
                for annotation in row.get("annotations", []):
                    target = annotation.get("target")
                    if target not in names:
                        continue
                    class_id = names.index(target)
                    box = list(map(float, annotation["box"]))
                    annotation_counts[f"{split}:{target}:all"] += 1
                    polygon = None
                    source = annotation.get("source")
                    kind = annotation.get("kind")
                    exact_original = _row_shape_is_exact(row, annotation)
                    if native_shapes and split == "train" and exact_original and kind in SHAPE_KINDS:
                        try:
                            ref = annotation["annotation_ref"]
                            if kind == "source_mask":
                                key = (source, ref)
                                if key not in mask_cache:
                                    mask_cache[key] = _mask_components(readers[source].read(ref))
                                components = mask_cache[key]
                                component_index = int(annotation["source_box_index"])
                                points = components[component_index] if 0 <= component_index < len(components) else None
                            else:
                                key = (source, ref)
                                if key not in polygon_cache:
                                    polygon_cache[key] = _labelme_polygons(readers[source].read(ref))
                                components = polygon_cache[key]
                                component_index = int(annotation["source_box_index"])
                                points = components[component_index] if 0 <= component_index < len(components) else None
                            polygon = _map_points_to_box(points, box) if points is not None else None
                        except (KeyError, ValueError, OSError, json.JSONDecodeError, IndexError):
                            polygon = None
                        if polygon is not None and len(polygon) >= 3:
                            eligible_counts[f"{source}:{target}"] += 1
                            eligible_counts[f"train:{target}"] += 1
                        else:
                            shape_failures[f"{source}:{target}"] += 1
                    if polygon is None:
                        polygon = _rectangle(box)
                    flattened = " ".join(f"{float(value):.8f}" for value in polygon.reshape(-1))
                    lines.append(f"{class_id} {flattened}")
                (label_dir / f"{image.stem}.txt").write_text(
                    "\n".join(lines) + ("\n" if lines else ""), encoding="utf8"
                )
                if image_counts[split] % 500 == 0:
                    print(f"Built {split} segmentation labels: {image_counts[split]}", flush=True)
    finally:
        for archive in readers.values():
            archive.close()

    view = {
        "path": destination.as_posix(),
        "train": (source_root / dataset["train"]).resolve().as_posix()
                 if not Path(dataset["train"]).is_absolute() else Path(dataset["train"]).as_posix(),
        "val": (source_root / dataset["val"]).resolve().as_posix()
               if not Path(dataset["val"]).is_absolute() else Path(dataset["val"]).as_posix(),
        "names": names,
        "toothpic_label_root": destination.as_posix(),
    }
    dataset_path = destination / "dataset.yaml"
    dataset_path.write_text(yaml.safe_dump(view, sort_keys=False), encoding="utf8")
    (destination / "label_index.json").write_text(
        json.dumps(label_index, sort_keys=True) + "\n", encoding="utf8"
    )
    (destination / "export.json").write_text(
        json.dumps({"policy": "v2-annotation-robustness-local-view", "source_manifest_sha256": source_manifest_sha},
                   indent=2) + "\n",
        encoding="utf8",
    )
    metadata = {
        "schema_version": 1,
        "mode": mode,
        "path": destination.as_posix(),
        "dataset_yaml_path": dataset_path.as_posix(),
        "source_manifest_sha256": source_manifest_sha,
        "dataset_yaml_sha256": file_sha256(dataset_path),
        "native_shape_targets_train_only": True,
        "validation_targets": "locked V2 boxes represented as rectangles",
        "test_included": False,
        "source_images_referenced": dict(image_counts),
        "training_annotation_counts": {
            target: annotation_counts.get(f"train:{target}:all", 0) for target in names
        },
        "eligible_native_shapes_train_by_source_class": dict(eligible_counts),
        "shape_fallbacks_by_source_class": dict(shape_failures),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf8")
    return metadata


@contextmanager
def use_segmentation_label_view(dataset_yaml: Path):
    """Map official V2 image paths to run-local segmentation labels without copying images."""
    data = yaml.safe_load(Path(dataset_yaml).read_text(encoding="utf8"))
    label_root = Path(data["toothpic_label_root"]).resolve() / "labels"
    label_index = json.loads((label_root.parent / "label_index.json").read_text(encoding="utf8"))
    import ultralytics.data.dataset as dataset_module

    def labels_for(images):
        output = []
        for image in images:
            path = Path(image).resolve()
            split = label_index.get(path.stem)
            if split not in {"train", "valid"}:
                raise ValueError(f"Segmentation view received an image outside V2 train/validation: {image}")
            label = label_root / split / f"{path.stem}.txt"
            if not label.is_file():
                raise FileNotFoundError(f"Missing run-local segmentation label: {label}")
            output.append(str(label))
        return output

    from unittest.mock import patch
    with patch.object(dataset_module, "img2label_paths", labels_for):
        yield
