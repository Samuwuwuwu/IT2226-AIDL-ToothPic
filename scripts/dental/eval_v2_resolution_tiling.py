"""Compare full-frame and native Ultralytics tiled inference on V2.1 validation only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import yaml
from ultralytics import YOLO
from ultralytics.data.utils import tile_windows

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ml/src"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validation_images(data: dict) -> tuple[Path, list[Path]]:
    root = Path(data["path"]).resolve()
    entry = Path(data["val"])
    entry = entry if entry.is_absolute() else root / entry
    if entry.is_dir():
        allowed = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        paths = sorted(path.resolve() for path in entry.iterdir() if path.suffix.lower() in allowed)
    else:
        paths = [Path(line.strip()).resolve() for line in entry.read_text(encoding="utf8").splitlines()
                 if line.strip()]
    if not paths:
        raise ValueError(f"Frozen validation list is empty: {entry}")
    if any("test" in path.parts for path in paths):
        raise ValueError("Refusing to run a validation-only tiling study on test images")
    return root, paths


def write_view_yaml(base: dict, root: Path, images: list[Path], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    list_path = path.with_suffix(".txt")
    list_path.write_text("".join(f"{image}\n" for image in images), encoding="utf8")
    view = dict(base)
    view["path"] = str(root)
    view["val"] = str(list_path.resolve())
    path.write_text(yaml.safe_dump(view, sort_keys=False), encoding="utf8")
    return path


def run_view(model: YOLO, data_path: Path, population: str, images: list[Path], tile: int | None,
             imgsz: int, batch: int, device: str, output: Path,
             augment: bool = False, nms_iou: float = 0.7) -> tuple[dict, list[dict]]:
    from aidl_ml.detection.label_view import use_label_view

    view_name = f"full_imgsz_{imgsz}" if tile is None else f"tile_{tile}_input_{imgsz}"
    if augment:
        if tile is not None:
            raise ValueError("Test-time augmentation is only defined for full-frame inference here")
        view_name += "_tta"
    if abs(nms_iou - 0.7) > 1e-9:
        view_name += f"_nms_{nms_iou:g}".replace(".", "p")
    run_name = f"{population}__{view_name}"
    kwargs = {
        "data": str(data_path.resolve()), "split": "val", "imgsz": imgsz, "batch": batch,
        "device": device, "workers": 0, "plots": False, "verbose": False,
        "project": str(output / "ultralytics"), "name": run_name, "exist_ok": False,
        "tile_overlap": 0.2, "augment": augment, "iou": nms_iou,
    }
    if tile is not None:
        kwargs["tile"] = tile
    with use_label_view(data_path):
        metrics = model.val(**kwargs)

    data = yaml.safe_load(data_path.read_text(encoding="utf8"))
    names = list(data["names"].values()) if isinstance(data["names"], dict) else list(data["names"])
    class_rows = []
    available = {int(value): i for i, value in enumerate(metrics.box.ap_class_index)}
    counts = list(map(int, metrics.nt_per_class))
    for class_id, class_name in enumerate(names):
        metric_index = available.get(class_id)
        class_rows.append({
            "population": population,
            "view": view_name,
            "source_images": len(images),
            "class": class_name,
            "ground_truth_boxes": counts[class_id] if class_id < len(counts) else 0,
            "precision": float(metrics.box.p[metric_index]) if metric_index is not None else 0.0,
            "recall": float(metrics.box.r[metric_index]) if metric_index is not None else 0.0,
            "ap50": float(metrics.box.ap50[metric_index]) if metric_index is not None else 0.0,
            "ap50_95": float(metrics.box.ap[metric_index]) if metric_index is not None else 0.0,
        })
    summary = {
        "population": population,
        "view": view_name,
        "source_images": len(images),
        "tile_source_pixels": tile,
        "tile_overlap": None if tile is None else 0.2,
        "imgsz": imgsz,
        "test_time_augmentation": augment,
        "nms_iou": nms_iou,
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "inference_ms_per_source_image": float(metrics.speed.get("inference", 0.0)),
        "ground_truth_boxes": int(sum(counts)),
    }
    return summary, class_rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path,
                        default=Path("data/detection/dental_canonical_v2_1/dataset.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Model input side for tiled inference")
    parser.add_argument("--full-frame-imgszs", type=int, nargs="+", default=[640, 1024],
                        help="Full-frame model input sides to compare")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--nms-iou", type=float, default=0.7,
                        help="NMS IoU threshold for validation prediction (default: 0.7)")
    parser.add_argument("--tile-sizes", type=int, nargs="+", default=[2048, 1280])
    parser.add_argument("--tta", action="store_true",
                        help="Also evaluate full-frame 640px YOLO test-time augmentation")
    parser.add_argument("--by-primary-source", action="store_true",
                        help="Add validation subsets for each image's single primary source")
    parser.add_argument("--source-only", action="store_true",
                        help="Run only per-primary-source full-frame views; requires --by-primary-source")
    parser.add_argument("--no-tiles", action="store_true",
                        help="Skip tile variants and compare only requested full-frame settings")
    args = parser.parse_args()
    if args.source_only and not args.by_primary_source:
        parser.error("--source-only requires --by-primary-source")
    if not 0.0 < args.nms_iou <= 1.0:
        parser.error("--nms-iou must be in the interval (0, 1]")

    base = yaml.safe_load(args.dataset.read_text(encoding="utf8"))
    root, images = validation_images(base)
    import cv2

    shapes = {}
    for image in images:
        pixels = cv2.imread(str(image))
        if pixels is None:
            raise ValueError(f"Could not read validation image: {image}")
        shapes[image] = pixels.shape[:2]

    provenance = json.loads((root / "provenance.json").read_text(encoding="utf8"))
    names = list(base["names"].values()) if isinstance(base["names"], dict) else list(base["names"])
    tile_affected_populations = {}
    if not args.no_tiles:
        for tile in args.tile_sizes:
            affected = [image for image in images if max(shapes[image]) > tile]
            sources = Counter(provenance[image.stem]["primary_source"] for image in affected)
            positive_images = Counter()
            for image in affected:
                label = root / "labels" / "valid" / f"{image.stem}.txt"
                if label.is_file():
                    class_ids = {int(float(line.split()[0])) for line in label.read_text(encoding="utf8").splitlines()
                                 if line.strip()}
                    positive_images.update(names[class_id] for class_id in class_ids if class_id < len(names))
            tile_affected_populations[str(tile)] = {
                "source_images": len(affected),
                "images_by_primary_source": dict(sources),
                "positive_images_by_class": dict(positive_images),
            }

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    subsets = {} if args.source_only else {"all_validation": images}
    if not args.source_only and not args.no_tiles:
        for tile in args.tile_sizes:
            affected = [image for image in images if max(shapes[image]) > tile]
            if affected:
                subsets[f"sources_larger_than_{tile}"] = affected
    if args.by_primary_source:
        by_source: dict[str, list[Path]] = {}
        for image in images:
            source = provenance[image.stem]["primary_source"]
            by_source.setdefault(source, []).append(image)
        for source, source_images in sorted(by_source.items()):
            subsets[f"primary_source__{source}"] = source_images
    model = YOLO(str(args.checkpoint.resolve()))
    summary_rows, class_rows = [], []
    for population, subset in subsets.items():
        view_path = write_view_yaml(base, root, subset, output / "splits" / f"{population}.yaml")
        if population.startswith("primary_source__"):
            settings = [(None, args.imgsz, False)]
            if args.tta:
                settings.append((None, args.imgsz, True))
        else:
            settings = [(None, size, False) for size in args.full_frame_imgszs]
            if not args.no_tiles:
                settings.extend((tile, args.imgsz, False) for tile in args.tile_sizes
                                if population == "all_validation" or population == f"sources_larger_than_{tile}")
            if args.tta and population == "all_validation":
                settings.append((None, 640, True))
        for tile, input_size, augment in settings:
            summary, rows = run_view(model, view_path, population, subset, tile,
                                     input_size, args.batch, args.device, output, augment,
                                     nms_iou=args.nms_iou)
            summary["windows_processed"] = (
                len(subset) if tile is None else
                sum(len(tile_windows(shapes[image], tile, 0.2)) for image in subset)
            )
            summary["mean_windows_per_source"] = summary["windows_processed"] / len(subset)
            summary_rows.append(summary)
            class_rows.extend(rows)
            print(f"{population} {summary['view']}: {summary['source_images']} images, "
                  f"mAP50-95={summary['map50_95']:.5f}, "
                  f"inference={summary['inference_ms_per_source_image']:.1f} ms/source image", flush=True)

    summary_path = output / "summary.json"
    summary_path.write_text(json.dumps({
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256(args.checkpoint.resolve()),
        "dataset": str(args.dataset.resolve()),
        "dataset_yaml_sha256": sha256(args.dataset.resolve()),
        "dataset_lock_sha256": sha256(root / "dataset_lock.json"),
        "manifest_sha256": json.loads((root / "export.json").read_text(encoding="utf8"))
        .get("files_sha256", {}).get("manifest.jsonl"),
        "script_sha256": sha256(Path(__file__).resolve()),
        "evaluation_split": "validation only",
        "tile_affected_populations_by_threshold": tile_affected_populations,
        "native_resolution_shapes": {f"{w}x{h}": sum(shape == (h, w) for shape in shapes.values())
                                     for w, h in sorted({(shape[1], shape[0]) for shape in shapes.values()})},
        "runs": summary_rows,
    }, indent=2) + "\n", encoding="utf8")
    with (output / "per_class_metrics.csv").open("w", newline="", encoding="utf8") as stream:
        fields = ["population", "view", "source_images", "class", "ground_truth_boxes",
                  "precision", "recall", "ap50", "ap50_95"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(class_rows)
    print(f"Wrote resolution tiling comparison to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
