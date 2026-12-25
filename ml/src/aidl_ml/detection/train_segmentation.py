"""Train the paired YOLO-seg annotation-shape ablations on run-local views."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True, help="Detector checkpoint used for shared-backbone initialization")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    data_path = args.data.resolve()
    data = yaml.safe_load(data_path.read_text(encoding="utf8"))
    if not (data_path.parent / "view_metadata.json").is_file():
        parser.error("Segmentation data must be a generated run-local V2 view")
    initial_model = args.model.resolve()
    if not initial_model.is_file():
        parser.error(f"Missing initialization checkpoint: {initial_model}")

    import torch
    import ultralytics
    from ultralytics import YOLO

    run = args.project.resolve() / args.name
    if args.resume:
        checkpoint = run / "weights" / "last.pt"
        if not checkpoint.is_file():
            parser.error(f"Cannot resume without {checkpoint}")
        model = YOLO(str(checkpoint))
    else:
        if run.exists():
            parser.error(f"Run already exists: {run}")
        model = YOLO("yolo11s-seg.yaml")
        transfer = model.load(str(initial_model))
        if model.task != "segment":
            parser.error(f"Expected segmentation model, got {model.task}")

    kwargs = {
        "data": str(data_path),
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "device": args.device,
        "seed": args.seed,
        "patience": args.patience,
        "project": str(args.project.resolve()),
        "name": args.name,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "lrf": 0.01,
        "cos_lr": True,
        "warmup_epochs": 3.0,
        "weight_decay": 0.0005,
        "mosaic": 0.0,
        "mixup": 0.0,
        "copy_paste": 0.0,
        "degrees": 0.0,
        "translate": 0.1,
        "scale": 0.5,
        "shear": 0.0,
        "perspective": 0.0,
        "fliplr": 0.5,
        "flipud": 0.0,
        "hsv_h": 0.0,
        "hsv_s": 0.0,
        "hsv_v": 0.0,
        "workers": 4,
        "cache": "ram",
        "plots": False,
        "deterministic": True,
        "resume": args.resume,
        "verbose": False,
    }
    metadata = {
        "schema_version": 1,
        "task": "segmentation",
        "target_shape_mode": json.loads((data_path.parent / "view_metadata.json").read_text())["mode"],
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "training_arguments": kwargs,
        "segmentation_architecture": "YOLO11s-seg initialized from yolo11s.pt",
        "transfer_report": str(transfer) if not args.resume else "resumed from last.pt",
        "dataset_yaml_sha256": sha(data_path),
        "view_metadata_sha256": sha(data_path.parent / "view_metadata.json"),
        "detector_initialization_sha256": sha(initial_model),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor(),
        "cuda": torch.version.cuda,
        "git": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running",
    }
    started = time.monotonic()

    def record_start(trainer):
        run_dir = Path(trainer.save_dir)
        (run_dir / "experiment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf8")

    model.add_callback("on_pretrain_routine_start", record_start)
    try:
        from aidl_ml.detection.segmentation_view import use_segmentation_label_view
        with use_segmentation_label_view(data_path):
            model.train(**kwargs)
        metadata["status"] = "completed"
    except BaseException:
        metadata["status"] = "interrupted_or_failed"
        raise
    finally:
        metadata["elapsed_seconds"] = time.monotonic() - started
        metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save_dir = Path(getattr(getattr(model, "trainer", None), "save_dir", run))
        if save_dir.is_dir():
            (save_dir / "experiment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
