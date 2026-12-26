"""Train the dental detector on the official frozen dataset."""

import argparse
import hashlib
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from aidl_ml.detection import CLASSES


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_metadata(run, metadata):
    temporary = run / "experiment.json.tmp"
    temporary.write_text(json.dumps(metadata, indent=2), encoding="utf8")
    temporary.replace(run / "experiment.json")


def subset_yaml(dataset, train_count, val_count, seed):
    """Create deterministic lists referencing the existing exported images."""
    root = dataset.resolve().parent
    config = yaml.safe_load(dataset.read_text(encoding="utf8"))
    for key, count in (("train", train_count), ("val", val_count)):
        location = (root / config[key]).resolve()
        candidates = (list(location.iterdir()) if location.is_dir() else
                      [Path(p).resolve() for p in location.read_text(encoding="utf8").splitlines() if p])
        files = sorted((p for p in candidates if p.is_file()),
                       key=lambda p: hashlib.sha256(f"{seed}:{p.name}".encode()).digest())
        if not 0 < count <= len(files):
            raise ValueError(f"Invalid {key} subset size {count}")
        listing = root / f"subset_{seed}_{train_count}_{val_count}_{key}.txt"
        listing.write_text("\n".join(p.as_posix() for p in files[:count]) + "\n", encoding="utf8")
        config[key] = listing.as_posix()
    config.pop("test", None)
    target = root / f"subset_{seed}_{train_count}_{val_count}.yaml"
    target.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf8")
    return target


def validate_training_yaml(dataset, allow_pseudo=False):
    config = yaml.safe_load(dataset.read_text(encoding="utf8"))
    root = Path(config["path"]).resolve()
    export = json.loads((root / "export.json").read_text(encoding="utf8"))
    from aidl_ml.detection.dataset_export import POLICY, V2_POLICY, validate_export
    if export.get("policy") in {POLICY, V2_POLICY}:
        base = yaml.safe_load((root / "dataset.yaml").read_text(encoding="utf8"))
        names = list(config["names"])
        if names != list(base["names"]):
            if export.get("policy") != V2_POLICY or names != list(CLASSES[:-1]):
                raise ValueError("Only the V2 six-class view may change the exported class list")
        for key in ("path", "train", "val", "test"):
            if config.get(key) != base.get(key):
                raise ValueError(f"Training view changed the frozen {key} split")
        if config.get("toothpic_negative_policy", "positive_classes_only") not in {
                "positive_classes_only", "cross_class_closed_world"}:
            raise ValueError("Unknown V2 negative supervision policy")
        validate_export(root)
        import ultralytics.data.dataset as dataset_module
        from aidl_ml.detection.label_view import use_label_view
        for key, split in (("train", "train"), ("val", "valid"), ("test", "test")):
            location = (root / config[key]).resolve()
            paths = (sorted(p for p in location.iterdir() if p.is_file()) if location.is_dir() else
                     [Path(line).resolve() for line in location.read_text(encoding="utf8").splitlines() if line])
            expected = [root / "labels" / split / (path.stem + ".txt") for path in paths]
            if not all(path.is_file() for path in expected):
                raise ValueError(f"Missing frozen label files for {key}")
            if len(names) == 6:
                for label in expected:
                    for line in label.read_text(encoding="utf8").splitlines():
                        if line.strip() and int(float(line.split()[0])) >= len(names):
                            raise ValueError(f"Six-class view contains unsupported target: {label}")
            with use_label_view(dataset):
                mapped = [Path(p).resolve() for p in dataset_module.img2label_paths([str(p) for p in paths])]
            if mapped != [p.resolve() for p in expected]:
                raise ValueError(f"Official {key} images do not map to their frozen labels")
        return root
    if export["include_pseudo"] and not allow_pseudo:
        raise ValueError("Pseudo-label export requires --allow-pseudo")
    source_root = root
    if export["include_pseudo"]:
        source_root = Path(export["source_export"]).resolve()
        if digest(source_root / "export.json") != export["source_export_sha256"]:
            raise ValueError("Source export changed")
    from aidl_ml.detection.label_view import image_source
    view_source = image_source(root)
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf8"))
    for key, split in (("train", "train"), ("val", "valid")):
        location = (root / config[key]).resolve()
        files = list(location.iterdir()) if location.is_dir() else [
            Path(line).resolve() for line in location.read_text(encoding="utf8").splitlines() if line]
        if not files:
            raise ValueError(f"Empty {key} split")
        for file in files:
            allowed = {(view_source or source_root) / "images" / split}
            if export["include_pseudo"] and split == "train":
                allowed.add(root / "images/train")
            if file.parent not in allowed or provenance[file.stem]["split"] != split:
                raise ValueError(f"{key} contains an image outside its assigned split")
    return root


def validate_resume(checkpoint, dataset, args):
    previous = json.loads((checkpoint.parent.parent / "experiment.json").read_text(encoding="utf8"))
    if previous["dataset_sha256"] != digest(dataset):
        raise ValueError("Resume dataset differs from the original run")
    for key in ("mode", "epochs", "batch", "imgsz", "seed", "patience", "save_period"):
        if previous["arguments"].get(key, False) != getattr(args, key):
            raise ValueError(f"Resume setting differs: {key}")
    current_config = yaml.safe_load(Path(dataset).read_text(encoding="utf8"))
    data_root = Path(current_config["path"]).resolve()
    provenance_hash = previous.get("provenance_sha256")
    if provenance_hash and provenance_hash != digest(data_root / "provenance.json"):
        raise ValueError("Resume provenance differs from the original run")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/detection/dental_canonical/dataset.yaml"))
    parser.add_argument("--model", default="yolo11s.pt")
    parser.add_argument("--mode", choices=("standard", "partial"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--save-period", type=int, default=10)
    parser.add_argument("--project", type=Path, default=Path("ml/runs/detection"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--resume", type=Path, help="Resume from a trusted last.pt")
    parser.add_argument("--allow-derived-v2", action="store_true",
                        help="Train from a locally derived V2 export with its own provenance (never alters the frozen V2 export).")
    args = parser.parse_args()

    config = yaml.safe_load(args.data.read_text(encoding="utf8"))
    export = json.loads((Path(config["path"]).resolve() / "export.json").read_text(encoding="utf8"))
    from aidl_ml.detection.dataset_export import (OFFICIAL_ROOT, OFFICIAL_V2_ROOT,
                                                  POLICY, V2_POLICY)
    policy = export.get("policy")
    expected_root = (OFFICIAL_ROOT if policy == POLICY else
                     OFFICIAL_V2_ROOT if policy == V2_POLICY else None)
    derived_v2 = (args.allow_derived_v2 and policy == V2_POLICY
                  and Path(config["path"]).resolve() != OFFICIAL_V2_ROOT.resolve()
                  and export.get("derived_from") == str(OFFICIAL_V2_ROOT.resolve()))
    if not derived_v2 and (expected_root is None or Path(config["path"]).resolve() != expected_root.resolve()):
        parser.error("Training requires the official frozen dental dataset.")
    args.mode = args.mode or ("partial" if policy == V2_POLICY else "standard")
    if policy == V2_POLICY and args.mode != "partial":
        parser.error("V2 has source-positive-only labels; use --mode partial.")

    import torch
    import ultralytics
    from ultralytics import YOLO

    dataset = args.data
    validate_training_yaml(dataset)
    if not args.resume and (args.project / args.name).exists():
        raise FileExistsError("Choose a new experiment name")
    if args.resume:
        validate_resume(args.resume, dataset, args)
    model = YOLO(str(args.resume or args.model))
    kwargs = dict(data=str(dataset.resolve()), epochs=args.epochs, batch=args.batch,
                  imgsz=args.imgsz, device=args.device, seed=args.seed, patience=args.patience,
                  project=str(args.project.resolve()),
                  name=args.name, workers=int(config.get("toothpic_workers", 0)),
                  cache=config.get("toothpic_cache", False),
                  save_period=args.save_period, mosaic=float(config.get("toothpic_mosaic", 0.0)),
                  close_mosaic=int(config.get("toothpic_close_mosaic", 0)),
                  plots=bool(config.get("toothpic_plots", False)), deterministic=True,
                  box=float(config.get("toothpic_box_gain", 7.5)),
                  dfl=float(config.get("toothpic_dfl_gain", 1.5)),
                  perspective=float(config.get("toothpic_perspective", 0.0)))
    # Recipe-controlled augmentation. Older inline plans retain their historical defaults.
    augmentation = config.get("toothpic_augmentation", {
        "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0, "degrees": 0.0,
        "translate": 0.1, "scale": 0.5, "shear": 0.0,
        "perspective": float(config.get("toothpic_perspective", 0.0)),
        "flipud": 0.0, "fliplr": 0.5, "mixup": 0.0, "copy_paste": 0.0,
    })
    allowed_augmentation = {"hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale",
                            "shear", "perspective", "flipud", "fliplr", "mixup", "copy_paste"}
    unknown_augmentation = set(augmentation) - allowed_augmentation
    if unknown_augmentation:
        parser.error(f"Unsupported recipe augmentation settings: {sorted(unknown_augmentation)}")
    kwargs.update(augmentation)
    optional_training_settings = {
        "toothpic_optimizer": ("optimizer", str),
        "toothpic_lr0": ("lr0", float),
        "toothpic_lrf": ("lrf", float),
        "toothpic_momentum": ("momentum", float),
        "toothpic_weight_decay": ("weight_decay", float),
        "toothpic_cos_lr": ("cos_lr", bool),
        "toothpic_warmup_epochs": ("warmup_epochs", float),
        "toothpic_cls_pw": ("cls_pw", float),
    }
    for config_key, (argument_key, convert) in optional_training_settings.items():
        if config_key in config:
            kwargs[argument_key] = convert(config[config_key])
    if args.mode == "partial":
        from aidl_ml.detection.partial import ScopeTrainer
        kwargs["trainer"] = ScopeTrainer
    if args.resume:
        kwargs["resume"] = True
    started = time.monotonic()
    checkpoint = Path(getattr(model, "ckpt_path", "") or args.resume or args.model)
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
    data_root = Path(config["path"]).resolve()
    metadata = {"arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "dataset_sha256": digest(dataset), "export_sha256": digest(data_root / "export.json"),
                "manifest_sha256": export["files_sha256"]["manifest.jsonl"], "dataset_policy": policy,
                "recipe_id": config.get("toothpic_recipe_id"),
                "recipe_sha256": config.get("toothpic_recipe_sha256"),
                "resolved_recipe": config.get("toothpic_resolved_recipe"),
                "provenance_sha256": digest(data_root / "provenance.json"),
                "initial_checkpoint_sha256": digest(checkpoint) if checkpoint.is_file() else None,
                "started_utc": datetime.now(timezone.utc).isoformat(), "git": git, "git_dirty": dirty,
                "minimum_epochs_before_early_stopping": int(config.get("toothpic_minimum_epochs", 0)),
                "torch": torch.__version__, "ultralytics": ultralytics.__version__,
                "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor(),
                "cuda": torch.version.cuda, "status": "running"}

    def record_start(trainer):
        run = Path(trainer.save_dir)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        (run / ("launch_" + stamp + ".json")).write_text(json.dumps(metadata, indent=2), encoding="utf8")
        write_metadata(run, metadata)

    model.add_callback("on_pretrain_routine_start", record_start)

    def record_effective_training(trainer):
        selected = ("optimizer", "lr0", "lrf", "momentum", "weight_decay", "cos_lr",
                    "warmup_epochs", "cls_pw", "mosaic", "close_mosaic", "workers",
                    "cache", "epochs", "batch", "imgsz", "seed", "patience")
        metadata["effective_training_arguments"] = {
            key: getattr(trainer.args, key) for key in selected if hasattr(trainer.args, key)
        }
        metadata["active_loss_implementation"] = {
            "bbox_loss": getattr(trainer, "active_bbox_loss", None),
            "dfl_loss": getattr(trainer, "active_dfl_loss", None),
        }
        metadata["active_model_architecture"] = getattr(trainer, "active_model_architecture", None)
        optimizer = getattr(trainer, "optimizer", None)
        if optimizer is not None:
            metadata["resolved_optimizer"] = {
                "class": type(optimizer).__name__,
                "groups": [{"lr": group.get("lr"), "weight_decay": group.get("weight_decay"),
                            "momentum": group.get("momentum"),
                            "betas": list(group["betas"]) if "betas" in group else None}
                           for group in optimizer.param_groups],
            }
        write_metadata(Path(trainer.save_dir), metadata)

    model.add_callback("on_train_start", record_effective_training)
    try:
        from aidl_ml.detection.label_view import use_label_view
        with use_label_view(dataset):
            model.train(**kwargs)
        from aidl_ml.detection.checkpoint_provenance import record_checkpoint
        metadata["checkpoints"] = {}
        for checkpoint_path in (model.trainer.best, model.trainer.last):
            if checkpoint_path and Path(checkpoint_path).is_file():
                path = Path(checkpoint_path)
                if derived_v2:
                    record = {"policy": "dental-canonical-v2-derived", "derived_from": export["derived_from"],
                              "manifest_sha256": metadata["manifest_sha256"],
                              "checkpoint_sha256": digest(path)}
                else:
                    record = record_checkpoint(path, metadata["manifest_sha256"])
                recipe = metadata.get("resolved_recipe") or {}
                record["inference_preprocess"] = {
                    "mode": recipe.get("preprocess", "none"),
                    "scope": recipe.get("preprocess_scope", "train_val"),
                    "clahe_clip_limit": recipe.get("clahe_clip_limit", 2.0),
                    "clahe_tile_grid": recipe.get("clahe_tile_grid", [8, 8]),
                }
                path.with_suffix(".provenance.json").write_text(json.dumps(record, indent=2) + "\n",
                                                                  encoding="utf8")
                metadata["checkpoints"][path.name] = record
        metadata["status"] = "completed"
    except BaseException:
        metadata["status"] = "interrupted_or_failed"
        raise
    finally:
        trainer = getattr(model, "trainer", None)
        if trainer is not None and Path(trainer.save_dir).is_dir():
            metadata["elapsed_seconds"] = round(time.monotonic() - started, 3)
            write_metadata(Path(trainer.save_dir), metadata)


if __name__ == "__main__":
    main()
