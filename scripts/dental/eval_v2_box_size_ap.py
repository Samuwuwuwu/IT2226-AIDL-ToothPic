"""Compute validation AP by ground-truth box area for the frozen V2.1 split."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import yaml
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class


BINS = ((0.0, 0.005, "lt_0_5pct"), (0.005, 0.01, "0_5_to_1pct"),
        (0.01, 0.05, "1_to_5pct"), (0.05, 1.01, "gte_5pct"))
IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


def image_shape(path: Path) -> tuple[int, int]:
    import cv2
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Could not read validation image: {path}")
    return image.shape[:2]


def pairwise_iou(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    if not len(left) or not len(right):
        return np.zeros((len(left), len(right)), dtype=np.float32)
    lo = np.maximum(left[:, None, :2], right[None, :, :2])
    hi = np.minimum(left[:, None, 2:], right[None, :, 2:])
    inter = np.prod(np.maximum(hi - lo, 0.0), axis=-1)
    area_l = np.prod(np.maximum(left[:, 2:] - left[:, :2], 0.0), axis=-1)
    area_r = np.prod(np.maximum(right[:, 2:] - right[:, :2], 0.0), axis=-1)
    return inter / np.maximum(area_l[:, None] + area_r[None, :] - inter, 1e-9)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=Path("data/detection/dental_canonical_v2_1/dataset.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    data = yaml.safe_load(args.dataset.read_text(encoding="utf8"))
    names = list(data["names"].values()) if isinstance(data["names"], dict) else list(data["names"])
    root = Path(data["path"]).resolve()
    valid = Path(data["val"])
    valid = valid if valid.is_absolute() else root / valid
    images = sorted(p for p in valid.iterdir() if p.suffix.lower() in
                    {".jpg", ".jpeg", ".png", ".bmp", ".webp"}) if valid.is_dir() else [
                        Path(line.strip()) for line in valid.read_text(encoding="utf8").splitlines() if line.strip()]
    targets: dict[Path, list[dict]] = {}
    for image in images:
        h, w = image_shape(image)
        label_path = root / "labels" / "valid" / f"{image.stem}.txt"
        rows = []
        if label_path.is_file():
            for line in label_path.read_text(encoding="utf8").splitlines():
                values = line.split()
                if len(values) != 5:
                    continue
                cls, cx, cy, bw, bh = int(float(values[0])), *map(float, values[1:])
                rows.append({"class_id": cls, "box": np.asarray(
                    [(cx - bw / 2) * w, (cy - bh / 2) * h,
                     (cx + bw / 2) * w, (cy + bh / 2) * h], dtype=np.float32),
                    "area_fraction": bw * bh})
        targets[image.resolve()] = rows

    predictions: dict[Path, list[dict]] = {}
    model = YOLO(str(args.checkpoint.resolve()))
    stream = model.predict(source=[str(p) for p in images], stream=True, imgsz=args.imgsz,
                           batch=args.batch, device=args.device, conf=0.001, iou=0.7,
                           max_det=1000, workers=0, verbose=False, save=False)
    for result in stream:
        image_path = Path(result.path).resolve()
        rows = []
        if result.boxes is not None:
            for box in result.boxes:
                rows.append({"class_id": int(box.cls.item()),
                             "confidence": float(box.conf.item()),
                             "box": np.asarray(box.xyxy[0].tolist(), dtype=np.float32)})
        predictions[image_path] = rows
    print(f"Predicted {len(predictions)} validation images", flush=True)

    output_rows = []
    for class_id, class_name in enumerate(names):
        image_data = []
        for image in images:
            path = image.resolve()
            gt = [row for row in targets[path] if row["class_id"] == class_id]
            pred = [row for row in predictions.get(path, []) if row["class_id"] == class_id]
            gt_boxes = np.asarray([row["box"] for row in gt], dtype=np.float32).reshape(-1, 4)
            pred_boxes = np.asarray([row["box"] for row in pred], dtype=np.float32).reshape(-1, 4)
            image_data.append((path, gt, pred, pairwise_iou(pred_boxes, gt_boxes)))

        for lower, upper, bin_name in BINS:
            target_total = sum(sum(lower <= row["area_fraction"] < upper for row in gt)
                               for _, gt, _, _ in image_data)
            if target_total == 0:
                output_rows.append({"class": class_name, "size_bin": bin_name,
                                    "ground_truth_boxes": 0, "ap50": None, "ap50_95": None})
                continue

            pred_rows = []
            target_count = 0
            for image_index, (path, gt, pred, overlaps) in enumerate(image_data):
                bin_indices = [i for i, row in enumerate(gt) if lower <= row["area_fraction"] < upper]
                other_indices = [i for i, row in enumerate(gt) if i not in bin_indices]
                target_count += len(bin_indices)
                order = sorted(range(len(pred)), key=lambda i: pred[i]["confidence"], reverse=True)
                for pred_index in order:
                    pred_rows.append((image_index, pred_index, pred[pred_index]["confidence"],
                                      bin_indices, other_indices, overlaps[pred_index]))
            pred_rows.sort(key=lambda row: row[2], reverse=True)
            tp = np.zeros((len(pred_rows), len(IOU_THRESHOLDS)), dtype=np.float32)
            for threshold_index, threshold in enumerate(IOU_THRESHOLDS):
                used: dict[int, set[int]] = {}
                for pred_row_index, row in enumerate(pred_rows):
                    image_index, _, _, bin_indices, other_indices, overlaps = row
                    used_targets = used.setdefault(image_index, set())
                    best_target = None
                    best_overlap = float(threshold)
                    for target_index in bin_indices:
                        overlap = float(overlaps[target_index])
                        if overlap >= best_overlap and target_index not in used_targets:
                            best_target, best_overlap = target_index, overlap
                    if best_target is not None:
                        used_targets.add(best_target)
                        tp[pred_row_index, threshold_index] = 1
                    elif any(float(overlaps[i]) >= threshold for i in other_indices):
                        tp[pred_row_index, threshold_index] = -1
            if len(pred_rows):
                conf = np.asarray([row[2] for row in pred_rows], dtype=np.float32)
                pred_cls = np.full(len(pred_rows), class_id, dtype=np.int64)
                target_cls = np.full(target_count, class_id, dtype=np.int64)
                result = ap_per_class(tp, conf, pred_cls, target_cls, names={class_id: class_name})
                ap = result[5][0]
                ap50, ap50_95 = float(ap[0]), float(ap.mean())
            else:
                ap50 = ap50_95 = 0.0
            output_rows.append({"class": class_name, "size_bin": bin_name,
                                "ground_truth_boxes": target_count, "ap50": ap50, "ap50_95": ap50_95})

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["class", "size_bin", "ground_truth_boxes", "ap50", "ap50_95"])
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"Wrote size-stratified validation AP to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
