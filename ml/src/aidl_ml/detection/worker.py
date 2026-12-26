"""Local, one-image inference worker. Load only trusted checkpoints."""

import argparse
import contextlib
import io
import json
import sys
import warnings
from pathlib import Path

from PIL import Image, ImageOps

from aidl_ml.detection import CLASSES
from aidl_ml.detection.train import digest


def predict(content, checkpoint, device="cpu"):
    from aidl_ml.detection.checkpoint_provenance import verify_checkpoint
    try:
        provenance = verify_checkpoint(checkpoint)
    except (OSError, ValueError) as exc:
        raise RuntimeError("A verified official dental checkpoint is required") from exc
    from ultralytics import YOLO

    if len(content) > 10 * 1024 * 1024:
        raise ValueError("Image exceeds the size limit")
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(content)) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"} or image.width * image.height > 25_000_000:
                raise ValueError("Unsupported image")
            raster = ImageOps.exif_transpose(image).convert("RGB")
    preprocess = provenance.get("inference_preprocess", {})
    mode = preprocess.get("mode", "none")
    if mode != "none":
        import cv2
        import numpy as np
        from aidl_ml.detection.partial import PhotometricView

        image_bgr = cv2.cvtColor(np.asarray(raster), cv2.COLOR_RGB2BGR)
        image_bgr = PhotometricView(
            mode,
            clahe_clip_limit=float(preprocess.get("clahe_clip_limit", 2.0)),
            clahe_tile_grid=preprocess.get("clahe_tile_grid", [8, 8]),
        )({"img": image_bgr})["img"]
        raster = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    with contextlib.redirect_stdout(sys.stderr):
        model = YOLO(str(checkpoint))
        active_classes = (
            [model.names[index] for index in range(len(model.names))]
            if isinstance(model.names, dict)
            else list(model.names)
        )
        if (not active_classes or len(set(active_classes)) != len(active_classes)
                or active_classes != [name for name in CLASSES if name in active_classes]):
            raise RuntimeError("Checkpoint class mapping does not match ToothPic")
        result = model.predict(raster, device=device, conf=0.25, verbose=False)[0]
    boxes = result.boxes
    findings = []
    if boxes is not None:
        for cls, score, box in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxyn.tolist()):
            findings.append({"class_name": active_classes[int(cls)], "confidence": score,
                             "box": [max(0.0, min(1.0, x)) for x in box]})
    sha = digest(checkpoint)
    return {"findings": findings, "model_version": "yolo11-" + sha[:12],
            "checkpoint_sha256": sha, "provenance": "toothpic_detection_checkpoint"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    try:
        result = predict(sys.stdin.buffer.read(10 * 1024 * 1024 + 1), args.checkpoint, args.device)
    except (ValueError, OSError, Image.DecompressionBombWarning):
        print(json.dumps({"error": "invalid_image"}))
        return 2
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
