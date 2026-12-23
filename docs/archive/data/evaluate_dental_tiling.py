"""Compare full-image and overlapping-tile inference on the frozen validation set."""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from aidl_ml.detection import CLASSES
from aidl_ml.detection.checkpoint_provenance import verify_checkpoint
from aidl_ml.detection.data import sha
from aidl_ml.detection.dataset_export import OFFICIAL_ROOT, validate_export
from PIL import Image
from torchvision.ops import batched_nms
from ultralytics.engine.validator import BaseValidator
from ultralytics.models.yolo import YOLO
from ultralytics.utils.metrics import ap_per_class, box_iou

TILE_OVERLAP = 0.2
CONFIDENCE_FLOOR = 0.01
NMS_IOU = 0.7
MAX_DETECTIONS = 300


def tile_bounds(width, height):
    """Four overlapping crops, with ownership divided at the image midpoint."""
    tw = min(width, round(width / (2 - TILE_OVERLAP)))
    th = min(height, round(height / (2 - TILE_OVERLAP)))
    return [(x, y, x + tw, y + th) for y in (0, height - th) for x in (0, width - tw)]


def project_boxes(boxes, bounds, size, quadrant):
    """Map normalized crop boxes to the full image, retaining each center once."""
    width, height = size
    x0, y0, x1, y1 = bounds
    projected = boxes.clone()
    projected[:, [0, 2]] = (projected[:, [0, 2]] * (x1 - x0) + x0) / width
    projected[:, [1, 3]] = (projected[:, [1, 3]] * (y1 - y0) + y0) / height
    centers = (projected[:, :2] + projected[:, 2:]) / 2
    right, bottom = quadrant % 2 == 1, quadrant // 2 == 1
    keep = ((centers[:, 0] >= 0.5) if right else (centers[:, 0] < 0.5))
    keep &= ((centers[:, 1] >= 0.5) if bottom else (centers[:, 1] < 0.5))
    return projected, keep


def unpack(result):
    boxes = result.boxes
    return (boxes.xyxyn.detach().cpu(), boxes.conf.detach().cpu(), boxes.cls.detach().cpu().long())


def merge_predictions(parts):
    boxes, scores, classes = (torch.cat([p[i] for p in parts]) for i in range(3))
    keep = batched_nms(boxes, scores, classes, NMS_IOU)[:MAX_DETECTIONS]
    return boxes[keep], scores[keep], classes[keep]


def match_stats(prediction, annotations):
    boxes, scores, classes = prediction
    truth = torch.tensor([a["box"] for a in annotations], dtype=torch.float32).reshape(-1, 4)
    targets = torch.tensor([CLASSES.index(a["target"]) for a in annotations], dtype=torch.long)
    matcher = SimpleNamespace(iouv=torch.linspace(0.5, 0.95, 10))
    correct = BaseValidator.match_predictions(matcher, classes, targets, box_iou(truth, boxes))
    return correct.numpy(), scores.numpy(), classes.numpy(), targets.numpy()


def summarize(stats):
    tp, conf, pred, target = (np.concatenate([row[i] for row in stats]) for i in range(4))
    result = ap_per_class(tp, conf, pred, target, names=dict(enumerate(CLASSES)))
    _, _, precision, recall, f1, ap, indices, *_ = result
    return {"map50": float(ap[:, 0].mean()), "map50_95": float(ap.mean()),
            "classes": {CLASSES[int(c)]: {"ap50": float(ap[i, 0]), "ap50_95": float(ap[i].mean()),
                         "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])}
                        for i, c in enumerate(indices)}}


def predict(model, images, device, batch):
    output = []
    for start in range(0, len(images), batch):
        results = model.predict(images[start:start + batch], imgsz=640, rect=False, device=device,
                                conf=CONFIDENCE_FLOOR, iou=NMS_IOU, max_det=MAX_DETECTIONS,
                                augment=False, verbose=False, save=False)
        output.extend(unpack(result) for result in results)
    return output


def run(checkpoint, output, device, batch):
    validate_export(OFFICIAL_ROOT)
    verify_checkpoint(checkpoint)
    provenance = json.loads((OFFICIAL_ROOT / "provenance.json").read_text(encoding="utf8"))
    rows = sorted(((ident, row) for ident, row in provenance.items() if row["split"] == "valid"))
    model = YOLO(str(checkpoint))
    if list(model.names.values()) != list(CLASSES):
        raise ValueError("Unexpected checkpoint classes")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    stats = {name: [] for name in ("full", "tiles", "full_plus_tiles")}
    seconds = {"full_inference": 0.0, "tile_inference": 0.0}
    for start in range(0, len(rows), batch):
        group = rows[start:start + batch]
        images = []
        for _, row in group:
            with Image.open(row["image_path"]) as image:
                images.append(image.convert("RGB"))
        bounds = [tile_bounds(*im.size) for im in images]
        crops = [im.crop(box) for im, boxes in zip(images, bounds) for box in boxes]
        tick = time.monotonic()
        full = predict(model, images, device, batch)
        seconds["full_inference"] += time.monotonic() - tick
        tick = time.monotonic()
        cropped = predict(model, crops, device, batch)
        seconds["tile_inference"] += time.monotonic() - tick
        for i, (_, row) in enumerate(group):
            parts = []
            for quadrant, box in enumerate(bounds[i]):
                coords, scores, classes = cropped[4 * i + quadrant]
                coords, keep = project_boxes(coords, box, images[i].size, quadrant)
                parts.append((coords[keep], scores[keep], classes[keep]))
            for name, prediction in (("full", full[i]), ("tiles", merge_predictions(parts)),
                                     ("full_plus_tiles", merge_predictions([full[i], *parts]))):
                stats[name].append(match_stats(prediction, row["source_annotations"]))
        if start % (batch * 10) == 0:
            print(f"Validated {start + len(group)}/{len(rows)} photos", flush=True)
    report = {"split": "val", "images": len(rows), "checkpoint_sha256": sha(checkpoint),
              "manifest_sha256": sha(OFFICIAL_ROOT / "manifest.jsonl"), "imgsz": 640,
              "tile_overlap": TILE_OVERLAP, "confidence_floor": CONFIDENCE_FLOOR,
              "nms_iou": NMS_IOU, "max_detections": MAX_DETECTIONS, "rect": False,
              "inference_seconds": {k: round(v, 2) for k, v in seconds.items()},
              "metrics": {name: summarize(rows) for name, rows in stats.items()}}
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("ml/checkpoints/toothpic_detector/best.pt"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("Batch must be positive")
    report = run(args.checkpoint, args.output, args.device, args.batch)
    print(json.dumps({name: {k: v for k, v in values.items() if k != "classes"}
                      for name, values in report["metrics"].items()}, indent=2))


if __name__ == "__main__":
    main()
