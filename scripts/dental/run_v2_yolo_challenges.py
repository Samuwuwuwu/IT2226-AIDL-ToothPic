"""Run the V2 detector champion/challenger screen; never evaluates test data."""

from __future__ import annotations

import argparse
import csv
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ml/src"))
from aidl_ml.detection.segmentation_view import build_segmentation_view
from aidl_ml.detection.experiment_recipes import canonical_sha256, resolve_plan

PLAN = REPO / "ml/configs/dental_v2_yolo_20ep_challenges.yaml"
DATA = REPO / "data/detection/dental_canonical_v2/dataset.yaml"
MODEL = REPO / "ml/checkpoints/yolo11/yolo11s.pt"
RECIPE_CATALOG = REPO / "ml/configs/detection_recipes.yaml"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def code_fingerprint(plan_path: Path = PLAN) -> dict:
    paths = [plan_path, Path(__file__).resolve(), REPO / "ml/src/aidl_ml/detection/train.py",
             REPO / "ml/src/aidl_ml/detection/experiment_recipes.py", RECIPE_CATALOG,
             REPO / "ml/src/aidl_ml/detection/partial.py",
             REPO / "ml/src/aidl_ml/detection/train_segmentation.py",
             REPO / "ml/src/aidl_ml/detection/segmentation_view.py",
             REPO / "ml/src/aidl_ml/detection/label_view.py",
             REPO / "ml/src/aidl_ml/detection/dataset_export.py"]
    raw_plan = yaml.safe_load(plan_path.read_text(encoding="utf8"))
    model_yaml_values = [raw_plan.get("recipe_overrides", {}).get("model_yaml")]
    model_yaml_values.extend(arm.get("changes", {}).get("model_yaml") for arm in raw_plan.get("arms", []))
    for value in filter(None, model_yaml_values):
        model_yaml_path = Path(value)
        paths.append((model_yaml_path if model_yaml_path.is_absolute() else REPO / model_yaml_path).resolve())
    rows = {path.relative_to(REPO).as_posix(): sha(path) for path in paths}
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    return {"files": rows, "sha256": digest}


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf8")
    os.replace(temporary, path)


def append_promotion_event(session: Path, arm: dict) -> None:
    if arm.get("status") != "completed" or arm.get("promoted") is None:
        return
    ledger = session / "promotion_ledger.jsonl"
    event_id = ":".join((str(arm.get("arm_id")), str(arm.get("recipe_sha256")),
                         str(arm.get("seed", "")), str(bool(arm.get("promoted")))))
    if ledger.is_file():
        for line in ledger.read_text(encoding="utf8").splitlines():
            if not line.strip():
                continue
            try:
                if json.loads(line).get("event_id") == event_id:
                    return
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed promotion ledger line in {ledger}") from exc
    event = {
        "event_id": event_id,
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "arm_id": arm.get("arm_id"),
        "rank": arm.get("rank"),
        "parent_champion_id": arm.get("parent_champion"),
        "parent_recipe_sha256": arm.get("parent_recipe_sha256"),
        "parent_recipe": arm.get("parent_recipe"),
        "recipe_sha256": arm.get("recipe_sha256"),
        "resolved_recipe": arm.get("recipe"),
        "seed": arm.get("seed"),
        "validation_map50_95": arm.get("validation_map50_95"),
        "validation_by_class": arm.get("validation_by_class"),
        "promoted": bool(arm.get("promoted")),
        "reason": arm.get("promotion_reason"),
        "run_dir": arm.get("run_dir"),
    }
    with ledger.open("a", encoding="utf8", newline="\n") as stream:
        stream.write(json.dumps(event, sort_keys=True) + "\n")


def backfill_promotion_ledger(session: Path, state: dict) -> None:
    changed = False
    for arm in state.get("arms", {}).values():
        parent_id = arm.get("parent_champion")
        if parent_id and arm.get("parent_recipe") is None:
            parent = state.get("arms", {}).get(parent_id, {})
            parent_recipe = parent.get("recipe") or state.get("resolved_recipe")
            arm["parent_recipe"] = parent_recipe
            arm["parent_recipe_sha256"] = canonical_sha256({
                "profile": state.get("recipe_profile", "inline-legacy"), "values": parent_recipe,
            })
            changed = True
        if arm.get("seed") is None and state.get("screen_seed") is not None:
            arm["seed"] = state["screen_seed"]
            changed = True
        append_promotion_event(session, arm)
    if changed:
        write_json(session / "session.json", state)


def process_is_alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.windll.kernel32
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        kernel.GetExitCodeProcess.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel.CloseHandle.restype = wintypes.BOOL
        handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return kernel.GetLastError() == 5  # Access denied means it exists but is not ours to inspect.
        try:
            code = wintypes.DWORD()
            return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code)) and code.value == 259)
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def best_validation(run: Path) -> tuple[int, float]:
    results = run / "results.csv"
    if not results.is_file():
        raise FileNotFoundError(f"Missing training results: {results}")
    with results.open(newline="", encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    metric = "metrics/mAP50-95(B)"
    valid = [(int(float(row["epoch"])), float(row[metric])) for row in rows
             if row.get(metric, "").strip()]
    if not valid:
        raise ValueError(f"No validation {metric} values in {results}")
    return max(valid, key=lambda item: (item[1], -item[0]))


def make_view(base: dict, active_classes: list[str], recipe: dict,
              recipe_id: str, recipe_sha256: str) -> dict:
    view = dict(base)
    view["names"] = active_classes
    view["toothpic_recipe_id"] = recipe_id
    view["toothpic_recipe_sha256"] = recipe_sha256
    view["toothpic_resolved_recipe"] = copy.deepcopy(recipe)
    view["toothpic_augmentation"] = copy.deepcopy(recipe.get("augmentation", {}))
    view["toothpic_negative_policy"] = recipe["negative_policy"]
    view["toothpic_family_sampling"] = recipe["family_sampling"]
    view["toothpic_source_balanced_sampling"] = bool(recipe.get("source_balanced_sampling", False))
    view["toothpic_source_balance_max_weight"] = float(recipe.get("source_balance_max_weight", 2.0))
    view["toothpic_preprocess"] = recipe["preprocess"]
    view["toothpic_preprocess_scope"] = recipe.get("preprocess_scope", "train_val")
    view["toothpic_clahe_clip_limit"] = float(recipe.get("clahe_clip_limit", 2.0))
    view["toothpic_clahe_tile_grid"] = list(recipe.get("clahe_tile_grid", [8, 8]))
    view["toothpic_stochastic_clahe_probability"] = float(
        recipe.get("stochastic_clahe_probability", 0.0))
    view["toothpic_classification_loss"] = recipe.get("classification_loss", "bce")
    view["toothpic_quality_focal_beta"] = float(recipe.get("quality_focal_beta", 2.0))
    view["toothpic_varifocal_gamma"] = float(recipe.get("varifocal_gamma", 2.0))
    view["toothpic_varifocal_alpha"] = float(recipe.get("varifocal_alpha", 0.75))
    view["toothpic_box_regression_loss"] = recipe.get("box_regression_loss", "ciou")
    view["toothpic_wiou_alpha"] = float(recipe.get("wiou_alpha", 1.7))
    view["toothpic_wiou_delta"] = float(recipe.get("wiou_delta", 2.7))
    view["toothpic_wiou_momentum"] = float(recipe.get("wiou_momentum", 0.01))
    view["toothpic_mixstyle_probability"] = float(recipe.get("mixstyle_probability", 0.0))
    view["toothpic_mixstyle_alpha"] = float(recipe.get("mixstyle_alpha", 0.1))
    view["toothpic_mixstyle_stages"] = list(recipe.get("mixstyle_stages", []))
    view["toothpic_box_size_weight"] = bool(recipe.get("box_size_weight", False))
    view["toothpic_box_size_min_weight"] = float(recipe.get("box_size_min_weight", 0.5))
    view["toothpic_box_size_max_weight"] = float(recipe.get("box_size_max_weight", 2.0))
    view["toothpic_box_guided_zoom_probability"] = float(recipe.get("box_guided_zoom_probability", 0.0))
    view["toothpic_box_guided_zoom_max_area_fraction"] = float(
        recipe.get("box_guided_zoom_max_area_fraction", 0.01))
    view["toothpic_box_guided_zoom_factor"] = float(recipe.get("box_guided_zoom_factor", 2.0))
    view["toothpic_box_guided_zoom_placement"] = recipe.get("box_guided_zoom_placement", "before_mosaic")
    view["toothpic_box_guided_zoom_native_resolution"] = bool(
        recipe.get("box_guided_zoom_native_resolution", False))
    view["toothpic_box_guided_zoom_class_probabilities"] = recipe.get(
        "box_guided_zoom_class_probabilities", {})
    if recipe.get("model_yaml"):
        model_yaml_path = Path(recipe["model_yaml"])
        model_yaml_path = model_yaml_path if model_yaml_path.is_absolute() else REPO / model_yaml_path
        view["toothpic_model_yaml"] = str(model_yaml_path.resolve())
        view["toothpic_model_yaml_sha256"] = recipe.get("model_yaml_sha256")
    view["toothpic_perspective"] = recipe["perspective"]
    view["toothpic_box_gain"] = recipe["box_gain"]
    view["toothpic_dfl_gain"] = recipe["dfl_gain"]
    for key in ("target_jitter", "center_jitter_fraction", "size_jitter_min", "size_jitter_max",
                "mao_refinement", "mao_warmup_epochs", "mao_iou_threshold", "mao_update_fraction"):
        if key in recipe:
            view["toothpic_" + key] = recipe[key]
    training_keys = {
        "optimizer": "toothpic_optimizer",
        "lr0": "toothpic_lr0",
        "lrf": "toothpic_lrf",
        "momentum": "toothpic_momentum",
        "weight_decay": "toothpic_weight_decay",
        "cos_lr": "toothpic_cos_lr",
        "warmup_epochs": "toothpic_warmup_epochs",
        "cls_pw": "toothpic_cls_pw",
        "mosaic": "toothpic_mosaic",
        "close_mosaic": "toothpic_close_mosaic",
        "soft_dfl_sigma": "toothpic_soft_dfl_sigma",
        "plots": "toothpic_plots",
        "workers": "toothpic_workers",
        "cache": "toothpic_cache",
        "minimum_epochs": "toothpic_minimum_epochs",
    }
    for key, view_key in training_keys.items():
        if key in recipe:
            view[view_key] = recipe[key]
    return view


def apply_arm(recipe: dict, arm: dict) -> dict:
    updated = dict(recipe)
    change = arm.get("changes", {})
    supported_changes = {
        "negative_policy", "cross_class_unboxed_targets", "sampling", "source_balanced_sampling", "source_balance_max_weight",
        "preprocessing", "preprocessing_scope",
        "perspective", "box_loss_gain", "dfl_loss_gain", "epochs", "target_jitter",
        "center_jitter_fraction", "size_jitter_min", "size_jitter_max", "mao_refinement",
        "mao_warmup_epochs", "mao_iou_threshold", "mao_update_fraction", "optimizer", "lr0",
        "lrf", "momentum", "weight_decay", "cos_lr", "warmup_epochs", "cls_pw", "mosaic",
        "close_mosaic", "plots", "workers", "cache", "minimum_epochs", "soft_dfl_sigma",
        "box_regression_loss", "classification_loss", "quality_focal_beta", "varifocal_gamma",
        "varifocal_alpha", "wiou_alpha", "wiou_delta", "wiou_momentum", "clahe_clip_limit",
        "clahe_tile_grid", "stochastic_clahe_probability", "mixstyle_probability", "mixstyle_alpha",
        "mixstyle_stages", "box_size_weight", "box_size_min_weight", "box_size_max_weight",
        "box_guided_zoom_probability", "box_guided_zoom_max_area_fraction", "box_guided_zoom_factor",
        "box_guided_zoom_placement", "box_guided_zoom_native_resolution",
        "box_guided_zoom_class_probabilities", "augmentation_overrides", "model_yaml",
    }
    unknown = set(change) - supported_changes
    if unknown:
        raise ValueError(
            f"Arm {arm.get('id', '<unnamed>')} requests unimplemented recipe changes: {sorted(unknown)}. "
            "Refusing to run an arm that would silently become a different experiment."
        )
    if "negative_policy" in change:
        if change["negative_policy"] not in {"positive_classes_only", "cross_class_closed_world"}:
            raise ValueError(f"Unsupported negative policy: {change['negative_policy']}")
        updated["negative_policy"] = change["negative_policy"]
    if "cross_class_unboxed_targets" in change:
        updated["negative_policy"] = "cross_class_closed_world"
    if "sampling" in change:
        updated["family_sampling"] = True
    if change.get("source_balanced_sampling"):
        updated["source_balanced_sampling"] = True
    if "source_balance_max_weight" in change:
        updated["source_balance_max_weight"] = float(change["source_balance_max_weight"])
    if change.get("preprocessing"):
        updated["preprocess"] = change["preprocessing"]
    if change.get("preprocessing_scope"):
        updated["preprocess_scope"] = change["preprocessing_scope"]
    for key in ("box_regression_loss", "classification_loss", "quality_focal_beta", "varifocal_gamma",
                "varifocal_alpha", "wiou_alpha", "wiou_delta", "wiou_momentum", "clahe_clip_limit",
                "clahe_tile_grid", "stochastic_clahe_probability", "mixstyle_probability", "mixstyle_alpha",
                "mixstyle_stages", "box_size_weight", "box_size_min_weight", "box_size_max_weight",
                "box_guided_zoom_probability", "box_guided_zoom_max_area_fraction", "box_guided_zoom_factor",
                "box_guided_zoom_native_resolution", "box_guided_zoom_class_probabilities"):
        if key in change:
            updated[key] = change[key]
    if "box_guided_zoom_placement" in change:
        updated["box_guided_zoom_placement"] = change["box_guided_zoom_placement"]
    if "model_yaml" in change:
        updated["model_yaml"] = change["model_yaml"]
    if "augmentation_overrides" in change:
        overrides = change["augmentation_overrides"]
        if not isinstance(overrides, dict):
            raise ValueError("augmentation_overrides must be a mapping of YOLO augmentation names to values")
        updated["augmentation"] = {**updated.get("augmentation", {}), **overrides}
    if "perspective" in change:
        updated["perspective"] = float(change["perspective"])
    if "box_loss_gain" in change:
        updated["box_gain"] = float(change["box_loss_gain"])
    if "dfl_loss_gain" in change:
        updated["dfl_gain"] = float(change["dfl_loss_gain"])
    if "epochs" in change:
        updated["epochs"] = int(change["epochs"])
    for key in ("target_jitter", "center_jitter_fraction", "size_jitter_min", "size_jitter_max",
                "mao_refinement", "mao_warmup_epochs", "mao_iou_threshold", "mao_update_fraction"):
        if key in change:
            updated[key] = change[key]
    for key in ("optimizer", "lr0", "lrf", "momentum", "weight_decay", "cos_lr",
                "warmup_epochs", "cls_pw", "mosaic", "close_mosaic", "plots", "workers", "cache",
                "minimum_epochs", "soft_dfl_sigma"):
        if key in change:
            updated[key] = change[key]
    return updated


def validate_recipe_contract(recipe: dict, contract: dict | None) -> None:
    if not contract:
        return
    expected = contract.get("assertions", {})
    mismatches = {key: {"expected": value, "actual": recipe.get(key)}
                  for key, value in expected.items() if recipe.get(key) != value}
    if mismatches:
        raise ValueError(f"Resolved recipe violates locked recipe contract: {mismatches}")


def write_class_metrics(run: Path, view_path: Path, device: str, batch: int, output: Path,
                        imgsz: int = 640) -> dict:
    # Re-evaluate validation only to save per-class metrics. The test split is never selected here.
    import torch
    from ultralytics import YOLO

    model = YOLO(str(run / "weights/best.pt"))
    data = yaml.safe_load(view_path.read_text(encoding="utf8"))
    preprocess = data.get("toothpic_preprocess", "none")
    validator = None
    preprocess_scope = data.get("toothpic_preprocess_scope", "train_val")
    if preprocess != "none" and preprocess_scope == "train_val":
        from ultralytics.models.yolo.detect.val import DetectionValidator
        from aidl_ml.detection.partial import PhotometricView

        class PreprocessedDetectionValidator(DetectionValidator):
            def build_dataset(self, img_path, mode="val", batch=None):
                dataset = super().build_dataset(img_path, mode=mode, batch=batch)
                transforms = getattr(dataset, "transforms", None)
                if transforms is None or not hasattr(transforms, "transforms"):
                    raise RuntimeError("YOLO validation transform pipeline changed; refusing silent preprocessing skip")
                transforms.transforms.insert(0, PhotometricView(
                    preprocess,
                    clahe_clip_limit=float(data.get("toothpic_clahe_clip_limit", 2.0)),
                    clahe_tile_grid=data.get("toothpic_clahe_tile_grid", [8, 8])))
                return dataset

        validator = PreprocessedDetectionValidator
    from aidl_ml.detection.label_view import use_label_view
    if data.get("toothpic_label_root"):
        from aidl_ml.detection.segmentation_view import use_segmentation_label_view
        label_context = use_segmentation_label_view(view_path)
    else:
        label_context = use_label_view(view_path)
    with label_context:
        result = model.val(validator=validator, data=str(view_path.resolve()), split="val", imgsz=imgsz, batch=batch,
                           device=device, workers=0, plots=False, project=str(output.resolve()),
                           name="validation_summary", exist_ok=False, verbose=False)
    rows = {}
    for i, class_id in enumerate(result.box.ap_class_index):
        name = data["names"][int(class_id)]
        rows[name] = {"precision": float(result.box.p[i]), "recall": float(result.box.r[i]),
                      "ap50": float(result.box.ap50[i]), "ap50_95": float(result.box.ap[i]),
                      "reference_boxes": int(result.nt_per_class[int(class_id)])}
    val_entry = data["val"]
    val_path = Path(val_entry)
    if not val_path.is_absolute():
        val_path = Path(data["path"]) / val_path
    images = list(val_path.iterdir()) if val_path.is_dir() else [p for p in val_path.read_text().splitlines() if p]
    report = {"split": "validation", "images": len(images), "classes": rows,
              "map50": float(result.box.map50), "map50_95": float(result.box.map)}
    write_json(output / "class_metrics.json", report)
    return report


def box_iou(left: list[float], right: list[float]) -> float:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_left = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    area_right = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = area_left + area_right - intersection
    return intersection / union if union > 0 else 0.0


def write_error_bank(checkpoint: Path, view_path: Path, device: str, batch: int, output: Path,
                     imgsz: int = 640, augment: bool = False) -> dict:
    """Save a validation-only FP/FN bank at conf=.25 and IoU=.50 for inspection."""
    import cv2
    from ultralytics import YOLO

    data = yaml.safe_load(view_path.read_text(encoding="utf8"))
    root = Path(data["path"]).resolve()
    provenance_path = root / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf8")) if provenance_path.is_file() else {}
    val_path = Path(data["val"])
    if not val_path.is_absolute():
        val_path = root / val_path
    images = (sorted(p for p in val_path.iterdir() if p.suffix.lower() in
                     {".jpg", ".jpeg", ".png", ".bmp", ".webp"}) if val_path.is_dir() else
              [Path(p.strip()) for p in val_path.read_text(encoding="utf8").splitlines() if p.strip()])
    if not images:
        raise ValueError("Validation split contains no images for error-bank generation")
    labels = {}
    for path in images:
        label_path = root / "labels/valid" / f"{path.stem}.txt"
        rows = []
        if label_path.is_file():
            for line in label_path.read_text(encoding="utf8").splitlines():
                values = line.split()
                if len(values) != 5:
                    continue
                cls, cx, cy, width, height = int(float(values[0])), *map(float, values[1:])
                image = cv2.imread(str(path))
                if image is None:
                    raise ValueError(f"Unreadable validation image: {path}")
                ih, iw = image.shape[:2]
                rows.append({"class_id": cls,
                             "xyxy": [(cx - width / 2) * iw, (cy - height / 2) * ih,
                                      (cx + width / 2) * iw, (cy + height / 2) * ih]})
        labels[path.resolve()] = rows

    model = YOLO(str(checkpoint))
    counts = {name: {"tp": 0, "fp": 0, "fn": 0} for name in data["names"]}
    errors = {name: {"fp": [], "fn": []} for name in data["names"]}
    source_stats = defaultdict(lambda: {"images": set(), "families": set(), "reference_boxes": 0,
                                        "tp": 0, "fp": 0, "fn": 0})
    predictions = model.predict(source=[str(p) for p in images], stream=True, imgsz=imgsz,
                                batch=batch, device=device, conf=0.25, iou=0.7,
                                workers=0, verbose=False, save=False, augment=augment)
    for result in predictions:
        image_path = Path(result.path).resolve()
        image_id = image_path.stem
        image_provenance = provenance.get(image_id, {})
        family_id = image_provenance.get("photo_family_id") or image_provenance.get("split_group_id")
        provenance_fields = {
            "image_id": image_id,
            "primary_source": image_provenance.get("primary_source", "unknown"),
            "sources": image_provenance.get("sources", []),
            "photo_family_id": family_id,
        }
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Unreadable validation image: {image_path}")
        gt = labels[image_path]
        pred = []
        if result.boxes is not None:
            for box in result.boxes:
                pred.append({"class_id": int(box.cls.item()), "confidence": float(box.conf.item()),
                             "xyxy": [float(v) for v in box.xyxy[0].tolist()]})
        source_gt = defaultdict(list)
        for annotation in image_provenance.get("source_annotations", []):
            source_name, class_name = annotation.get("source"), annotation.get("target")
            box = annotation.get("box")
            if source_name and class_name in data["names"] and isinstance(box, list) and len(box) == 4:
                source_gt[(source_name, class_name)].append(
                    [float(box[0]) * image.shape[1], float(box[1]) * image.shape[0],
                     float(box[2]) * image.shape[1], float(box[3]) * image.shape[0]])
        for (source_name, class_name), source_boxes in source_gt.items():
            class_id = data["names"].index(class_name)
            source_predictions = [row for row in pred if row["class_id"] == class_id]
            matched_gt, matched_pred = set(), set()
            pairs = sorted(((box_iou(candidate["xyxy"], reference), pi, gi)
                            for pi, candidate in enumerate(source_predictions)
                            for gi, reference in enumerate(source_boxes)), reverse=True)
            for overlap, pi, gi in pairs:
                if overlap < 0.5:
                    break
                if pi not in matched_pred and gi not in matched_gt:
                    matched_pred.add(pi)
                    matched_gt.add(gi)
            stats = source_stats[(source_name, class_name)]
            stats["images"].add(image_id)
            stats["families"].add(family_id or image_id)
            stats["reference_boxes"] += len(source_boxes)
            stats["tp"] += len(matched_pred)
            stats["fp"] += len(source_predictions) - len(matched_pred)
            stats["fn"] += len(source_boxes) - len(matched_gt)
        for class_id, name in enumerate(data["names"]):
            gt_indices = [i for i, row in enumerate(gt) if row["class_id"] == class_id]
            pred_indices = [i for i, row in enumerate(pred) if row["class_id"] == class_id]
            matched_gt = set()
            matched_pred = set()
            pairs = sorted(((box_iou(pred[p]["xyxy"], gt[g]["xyxy"]), p, g)
                            for p in pred_indices for g in gt_indices), reverse=True)
            for overlap, p, g in pairs:
                if overlap < 0.5:
                    break
                if p not in matched_pred and g not in matched_gt:
                    matched_pred.add(p)
                    matched_gt.add(g)
            false_positives = [p for p in pred_indices if p not in matched_pred]
            false_negatives = [g for g in gt_indices if g not in matched_gt]
            counts[name]["tp"] += len(matched_pred)
            counts[name]["fp"] += len(false_positives)
            counts[name]["fn"] += len(false_negatives)
            for p in false_positives:
                errors[name]["fp"].append({"image": str(image_path), "focus": pred[p]["xyxy"],
                                           "confidence": pred[p]["confidence"], "gt": gt, "pred": pred,
                                           **provenance_fields})
            for g in false_negatives:
                errors[name]["fn"].append({"image": str(image_path), "focus": gt[g]["xyxy"],
                                           "confidence": None, "gt": gt, "pred": pred,
                                           **provenance_fields})

    output.mkdir(parents=True, exist_ok=True)
    sheets = []
    cell_w, cell_h, cols, per_sheet = 400, 300, 4, 24
    for name, groups in errors.items():
        for kind, rows in groups.items():
            if not rows:
                continue
            if kind == "fp":
                rows.sort(key=lambda row: row["confidence"], reverse=True)
            for sheet_index in range(0, min(len(rows), per_sheet * 3), per_sheet):
                selected = rows[sheet_index:sheet_index + per_sheet]
                sheet = __import__("numpy").full((cell_h * ((len(selected) + cols - 1) // cols),
                                                   cell_w * cols, 3), 245, dtype="uint8")
                for index, item in enumerate(selected):
                    image = cv2.imread(item["image"])
                    ih, iw = image.shape[:2]
                    scale = min((cell_w - 12) / iw, (cell_h - 38) / ih)
                    resized = cv2.resize(image, (max(1, round(iw * scale)), max(1, round(ih * scale))))
                    ox = (index % cols) * cell_w + (cell_w - resized.shape[1]) // 2
                    oy = (index // cols) * cell_h + 28
                    sheet[oy:oy + resized.shape[0], ox:ox + resized.shape[1]] = resized
                    source = item.get("primary_source", "unknown")
                    cv2.putText(sheet, f"{kind.upper()} {name} | {source} | {index + sheet_index + 1}",
                                ((index % cols) * cell_w + 6, (index // cols) * cell_h + 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 20), 1, cv2.LINE_AA)
                    for row in item["gt"]:
                        x1, y1, x2, y2 = [int(v * scale) for v in row["xyxy"]]
                        cv2.rectangle(sheet, (ox + x1, oy + y1), (ox + x2, oy + y2), (0, 180, 0), 2)
                    for row in item["pred"]:
                        x1, y1, x2, y2 = [int(v * scale) for v in row["xyxy"]]
                        color = (0, 0, 255) if row["class_id"] == data["names"].index(name) else (255, 120, 0)
                        cv2.rectangle(sheet, (ox + x1, oy + y1), (ox + x2, oy + y2), color, 2)
                destination = output / f"{name}_{kind}_{sheet_index // per_sheet + 1}.jpg"
                if not cv2.imwrite(str(destination), sheet):
                    raise OSError(f"Could not write contact sheet: {destination}")
                sheets.append(str(destination))
    records_path = output / "error_records.jsonl"
    with records_path.open("w", encoding="utf8") as stream:
        for name, groups in errors.items():
            for kind, rows in groups.items():
                for item in rows:
                    same_class_gt = [row for row in item["gt"] if row["class_id"] == data["names"].index(name)]
                    same_class_pred = [row for row in item["pred"]
                                       if row["class_id"] == data["names"].index(name)]
                    stream.write(json.dumps({
                        "error_type": kind,
                        "class": name,
                        "image": item["image"],
                        "focus_box_xyxy": item["focus"],
                        "confidence": item["confidence"],
                        "primary_source": item["primary_source"],
                        "sources": item["sources"],
                        "photo_family_id": item["photo_family_id"],
                        "same_class_ground_truth": same_class_gt,
                        "same_class_predictions": same_class_pred,
                    }) + "\n")
    report = {"split": "validation", "confidence_threshold": 0.25, "iou_threshold": 0.5,
              "test_time_augmentation": bool(augment),
              "counts": counts, "contact_sheets": sheets,
              "error_records": str(records_path),
              "source_positive_slice_metrics": [
                  {"source": source, "class": class_name,
                   "positive_images": len(stats["images"]), "photo_families": len(stats["families"]),
                   "reference_boxes": stats["reference_boxes"], "tp": stats["tp"],
                   "fp": stats["fp"], "fn": stats["fn"],
                   "precision": stats["tp"] / max(stats["tp"] + stats["fp"], 1),
                   "recall": stats["tp"] / max(stats["tp"] + stats["fn"], 1)}
                  for (source, class_name), stats in sorted(source_stats.items())
              ],
              "source_slice_policy": (
                  "source-annotated positive images only; same-class FP/FN at confidence 0.25 and IoU 0.50; "
                  "not a held-source benchmark and includes no source-negative-only images"
              )}
    write_json(output / "error_bank.json", report)
    return report


def write_summary(session: Path, state: dict, plan: dict) -> None:
    """Write an interruption-safe experiment summary and per-class CSV."""
    control_id = next((arm["id"] for arm in plan["arms"] if arm["kind"] == "baseline"), None)
    control = state.get("arms", {}).get(control_id, {})
    control_score = control.get("validation_map50_95")
    lines = [
        f"# {plan['name']}",
        "",
        f"- Status: {state.get('status', 'running')}",
        f"- Seed: {state.get('screen_seed')}",
        f"- Dataset manifest SHA-256: {state.get('manifest_sha256')}",
        f"- Recipe profile: {state.get('recipe_profile')}",
        f"- Base recipe SHA-256: {state.get('resolved_recipe_sha256')}",
        "- Test split: not evaluated",
        f"- Control arm: {control_id}",
        "",
        "## Overall results",
        "",
        "| Arm | Hypothesis | Best epoch | Val mAP50-95 | Delta vs control | Delta vs paired seg control | Runtime (min) | Decision |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    class_rows = []
    for arm in plan["arms"]:
        arm_id = arm["id"]
        result = state.get("arms", {}).get(arm_id, {})
        score = result.get("validation_map50_95")
        delta = None if score is None or control_score is None else float(score) - float(control_score)
        paired_id = result.get("matched_segmentation_control_id")
        paired_score = state.get("arms", {}).get(paired_id, {}).get("validation_map50_95")
        paired_delta = None if score is None or paired_score is None else float(score) - float(paired_score)
        experiment = {}
        run_dir = Path(result["run_dir"]) if result.get("run_dir") else None
        if run_dir and (run_dir / "experiment.json").is_file():
            try:
                experiment = json.loads((run_dir / "experiment.json").read_text(encoding="utf8"))
            except (OSError, json.JSONDecodeError):
                experiment = {}
        seconds = experiment.get("elapsed_seconds")
        if seconds is None and result.get("started_utc") and result.get("finished_utc"):
            try:
                seconds = (datetime.fromisoformat(result["finished_utc"]) -
                           datetime.fromisoformat(result["started_utc"])).total_seconds()
            except (TypeError, ValueError):
                seconds = None
        decision = ("skipped" if result.get("status") == "skipped" else
                    "pending" if result.get("status") != "completed" else
                    "control" if arm["kind"] == "baseline" else
                    "architecture probe" if arm["kind"] == "segmentation_probe" else
                    "candidate" if result.get("promoted") else "not promoted")
        score_text = "" if score is None else format(float(score), ".5f")
        delta_text = "" if delta is None else format(delta, "+.5f")
        runtime_text = "" if seconds is None else format(float(seconds) / 60, ".1f")
        lines.append(
            f"| {arm_id} | {arm.get('hypothesis', '')} | {result.get('best_epoch', '')} | "
            f"{score_text} | {delta_text} | "
            f"{'' if paired_delta is None else format(paired_delta, '+.5f')} | "
            f"{runtime_text} | {decision} |"
        )
        metrics = result.get("validation_by_class", {}).get("classes", {})
        control_metrics = control.get("validation_by_class", {}).get("classes", {})
        for class_name, values in metrics.items():
            baseline_values = control_metrics.get(class_name, {})
            class_rows.append({
                "arm": arm_id,
                "class": class_name,
                "precision": values.get("precision"),
                "recall": values.get("recall"),
                "ap50": values.get("ap50"),
                "ap50_95": values.get("ap50_95"),
                "delta_ap50_95_vs_control": (
                    None if values.get("ap50_95") is None or baseline_values.get("ap50_95") is None
                    else values["ap50_95"] - baseline_values["ap50_95"]),
            })
    lines.extend(["", "## Per-arm record", ""])
    for arm in plan["arms"]:
        result = state.get("arms", {}).get(arm["id"], {})
        lines.extend([
            f"### {arm['id']}",
            "",
            f"- Recipe profile: {result.get('recipe_profile', plan.get('recipe_profile', 'inline-legacy'))}",
            f"- Effective recipe SHA-256: {result.get('recipe_sha256', 'not run')}",
            f"- Suspected: {arm.get('hypothesis', 'No hypothesis recorded.')}",
            f"- Changed: {json.dumps(arm.get('changes', {}), sort_keys=True)}",
            f"- Happened: status {result.get('status', 'not started')}, "
            f"best epoch {result.get('best_epoch', 'n/a')}, "
            f"validation mAP50-95 {result.get('validation_map50_95', 'n/a')}.",
            f"- Conclusion: {result.get('promotion_reason', 'pending run')}",
            "",
        ])
    temporary = session / "summary.md.tmp"
    temporary.write_text("\n".join(lines) + "\n", encoding="utf8")
    os.replace(temporary, session / "summary.md")
    if class_rows:
        columns = ["arm", "class", "precision", "recall", "ap50", "ap50_95",
                   "delta_ap50_95_vs_control"]
        temporary_csv = session / "per_class_metrics.csv.tmp"
        with temporary_csv.open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(class_rows)
        os.replace(temporary_csv, session / "per_class_metrics.csv")


def preflight(session: Path, device: str, batch: int, plan_path: Path = PLAN) -> dict:
    import torch
    import ultralytics
    from aidl_ml.detection.dataset_export import OFFICIAL_V2_ROOT, validate_export

    raw_plan = yaml.safe_load(plan_path.read_text(encoding="utf8"))
    registry_path = REPO / raw_plan.get("recipe_registry", "ml/configs/detection_recipes.yaml")
    plan, registry_hash = resolve_plan(raw_plan, registry_path)
    dataset_yaml = REPO / plan.get("dataset", DATA.relative_to(REPO).as_posix())
    dataset_yaml = dataset_yaml.resolve()
    if not dataset_yaml.is_file():
        raise FileNotFoundError(f"Experiment dataset YAML is missing: {dataset_yaml}")
    base = yaml.safe_load(dataset_yaml.read_text(encoding="utf8"))
    data_root = Path(base["path"]).resolve()
    export_path = data_root / "export.json"
    export = json.loads(export_path.read_text(encoding="utf8"))
    if export.get("policy") != "dental-canonical-v2":
        raise ValueError(f"Unsupported detector export policy: {export.get('policy')}")
    official_root = Path(OFFICIAL_V2_ROOT).resolve()
    derived_v2 = (data_root != official_root and
                  Path(str(export.get("derived_from", ""))).resolve() == official_root)
    if data_root != official_root and not (plan.get("allow_derived_v2") and derived_v2):
        raise ValueError("The plan points to a non-official export without explicit derived-V2 permission")
    checked = validate_export(data_root)
    if checked["manifest_sha256"] != export["files_sha256"]["manifest.jsonl"]:
        raise ValueError("V2 manifest validation returned a different digest")
    recipe = dict(plan["base_recipe"])
    effective_batch = int(batch if batch is not None else recipe.get("batch", 8))
    if effective_batch < 1:
        raise ValueError("Batch size must be positive")
    recipe["batch"] = effective_batch
    plan["base_recipe"] = recipe
    validate_recipe_contract(recipe, plan.get("recipe_contract"))
    plan["resolved_recipe_sha256"] = canonical_sha256(
        {"profile": plan["recipe_profile"], "values": recipe}
    )
    plan["recipe_catalog_sha256"] = registry_hash
    model_path = REPO / recipe.get("model", MODEL.relative_to(REPO).as_posix())
    model_path = model_path.resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Pinned model initialization is missing: {model_path}")
    for arm in plan["arms"]:
        candidate = dict(recipe) if arm["kind"] == "baseline" else apply_arm(recipe, arm)
        if candidate.get("model_yaml"):
            model_yaml = Path(candidate["model_yaml"])
            model_yaml = model_yaml if model_yaml.is_absolute() else REPO / model_yaml
            model_yaml = model_yaml.resolve()
            if not model_yaml.is_file():
                raise FileNotFoundError(f"Configured model YAML is missing: {model_yaml}")
    if device.lower() not in {"cpu", "-1"} and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot see a CUDA device")
    free_bytes = shutil.disk_usage(session.parent).free
    if free_bytes < 1024**3:
        raise RuntimeError(f"Only {free_bytes / 1024**3:.2f} GiB free; refusing a long run below 1 GiB")
    active = list(plan["active_classes"])
    if active != list(base["names"][:6]) or len(base["names"]) != 7:
        raise ValueError("Unexpected V2 class order; refusing to train a mismapped six-class head")
    return {"plan": plan, "plan_path": plan_path, "base": base, "export": export, "checked_export": checked,
            "dataset_yaml": dataset_yaml, "data_root": data_root, "model_path": model_path,
            "batch": effective_batch, "derived_v2": derived_v2,
            "environment": {"python": sys.version, "torch": torch.__version__,
                            "ultralytics": ultralytics.__version__,
                            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
                            "free_disk_bytes_at_start": free_bytes}}


def run(session: Path, device: str, seed: int, batch: int, plan_path: Path = PLAN) -> int:
    check = preflight(session, device, batch, plan_path)
    plan, base, export = check["plan"], check["base"], check["export"]
    dataset_yaml, data_root, model_path = check["dataset_yaml"], check["data_root"], check["model_path"]
    batch = check["batch"]
    code_hashes = code_fingerprint(plan_path)
    active = list(plan["active_classes"])
    lock_setting = plan.get("dataset_lock")
    lock_path = (REPO / lock_setting).resolve() if lock_setting else (
        REPO / "docs/data/dental_canonical_v2.lock.json"
        if data_root == DATA.parent.resolve() else data_root / "dataset_lock.json"
    )
    provenance_path = data_root / "provenance.json"
    manifest_sha = export["files_sha256"]["manifest.jsonl"]
    state = None
    if session.exists() and any(session.iterdir()):
        state_path = session / "session.json"
        if state_path.is_file():
            state = json.loads(state_path.read_text(encoding="utf8"))
            for key, expected in (("plan_sha256", sha(plan_path)), ("manifest_sha256", manifest_sha),
                                  ("model_sha256", sha(model_path)), ("code_sha256", code_hashes["sha256"]),
                                  ("dataset_yaml_sha256", sha(dataset_yaml)),
                                  ("recipe_catalog_sha256", plan["recipe_catalog_sha256"])):
                if state.get(key) != expected:
                    raise ValueError(f"Existing session {key} differs; refusing unsafe resume")
        else:
            children = list(session.iterdir())
            allowed = {"segmentation_views", "visuals"}
            if any(child.name not in allowed or not child.is_dir() for child in children):
                raise FileExistsError(f"Session directory is non-empty but has no state: {session}")
    if state is None:
        session.mkdir(parents=True, exist_ok=True)
        state = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                 "status": "running", "plan_sha256": sha(plan_path),
                 "dataset_lock_sha256": sha(lock_path) if lock_path.is_file() else None,
                 "dataset_yaml": str(dataset_yaml), "dataset_yaml_sha256": sha(dataset_yaml),
                 "dataset_root": str(data_root), "manifest_sha256": manifest_sha,
                 "provenance_sha256": sha(provenance_path), "model_sha256": sha(model_path),
                 "recipe_profile": plan["recipe_profile"],
                 "resolved_recipe": plan["base_recipe"],
                 "resolved_recipe_sha256": plan["resolved_recipe_sha256"],
                 "recipe_catalog_sha256": plan["recipe_catalog_sha256"],
                 "code_sha256": code_hashes["sha256"], "code_files_sha256": code_hashes["files"],
                 "code_revision": subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO,
                     capture_output=True, text=True, check=True).stdout.strip(),
                 "training_environment": check["environment"],
                 "device": device, "batch": batch, "screen_seed": seed,
                 "test_policy": "not evaluated by this orchestrator", "champion": None, "arms": {}}
        write_json(session / "session.json", state)

    backfill_promotion_ledger(session, state)

    fixed_control = plan.get("comparison_mode") == "fixed_control"
    if fixed_control:
        recipe = dict(plan["base_recipe"])
    else:
        recipe = {"negative_policy": "positive_classes_only", "family_sampling": False,
                  "preprocess": "none", "preprocess_scope": "train_val", "perspective": 0.0,
                  "box_gain": 7.5, "dfl_gain": 1.5,
                  "epochs": int(plan["fixed_training"]["epochs"])}
    if state.get("champion"):
        if not fixed_control:
            recipe.update(state["champion"]["recipe"])
    config_dir = session / "configs"
    config_dir.mkdir(exist_ok=True)
    run_root = session / "runs"
    run_root.mkdir(exist_ok=True)
    arm_defs = plan["arms"]
    if fixed_control:
        completed = [arm_id for arm_id, row in state["arms"].items() if row.get("status") == "completed"]
        next_index = max((next((i for i, arm in enumerate(arm_defs) if arm["id"] == arm_id), -1)
                          for arm_id in completed), default=-1) + 1
        arm_defs = arm_defs[next_index:]
    elif state["champion"]:
        # A resumed session starts after the last recorded arm, retaining its champion recipe.
        completed = [arm_id for arm_id, row in state["arms"].items() if row.get("status") == "completed"]
        next_index = max((next((i for i,a in enumerate(arm_defs) if a["id"] == arm_id), -1) for arm_id in completed), default=-1) + 1
        arm_defs = arm_defs[next_index:]
        recipe.update(state["champion"]["recipe"])

    segmentation_views = {}
    for index, arm in enumerate(arm_defs):
        arm_id = arm["id"]
        parent_recipe = recipe if fixed_control else recipe
        candidate = (dict(parent_recipe) if arm["kind"] == "baseline" else
                     apply_arm(recipe if not fixed_control else plan["base_recipe"], arm))
        candidate = dict(candidate)
        candidate["batch"] = batch
        if candidate.get("model_yaml"):
            model_yaml = Path(candidate["model_yaml"])
            model_yaml = model_yaml if model_yaml.is_absolute() else REPO / model_yaml
            model_yaml = model_yaml.resolve()
            if not model_yaml.is_file():
                raise FileNotFoundError(f"Configured model YAML is missing: {model_yaml}")
            candidate["model_yaml"] = model_yaml.relative_to(REPO).as_posix()
            candidate["model_yaml_sha256"] = sha(model_yaml)
        validate_recipe_contract(candidate, plan.get("recipe_contract"))
        control_id = next((item["id"] for item in plan["arms"] if item["kind"] == "baseline"), None)
        parent_id = (None if arm["kind"] == "baseline" else
                     control_id if fixed_control else
                     (state["champion"]["arm_id"] if state.get("champion") else None))
        parent_snapshot = (None if arm["kind"] == "baseline" else
                           dict(plan["base_recipe"]) if fixed_control else dict(recipe))
        parent_recipe_sha = (canonical_sha256(
            {"profile": plan.get("recipe_profile", "inline-legacy"), "values": parent_snapshot}
        ) if parent_snapshot is not None else None)
        candidate_recipe_sha = canonical_sha256(
            {"profile": plan.get("recipe_profile", "inline-legacy"), "values": candidate}
        )
        arm_state = state["arms"].get(arm_id, {})
        if arm_state.get("status") == "skipped":
            write_json(session / "session.json", state)
            write_summary(session, state, plan)
            print(f"SKIPPED {arm_id}: {arm_state.get('skip_reason', 'marked skipped')}", flush=True)
            continue
        arm_dir = run_root / f"{arm_id}_s{seed}"
        segmentation_probe = arm["kind"] == "segmentation_probe"
        if segmentation_probe:
            shape_mode = arm["target_shape_mode"]
            if shape_mode not in segmentation_views:
                segmentation_views[shape_mode] = build_segmentation_view(
                    data_root, session / "segmentation_views" / shape_mode,
                    native_shapes=(shape_mode == "native_train_shapes"),
                )
            view_path = Path(segmentation_views[shape_mode]["path"]) / "dataset.yaml"
            training_batch = int(plan.get("segmentation_batch", 8))
            command = [
                sys.executable, "-u", "-m", "aidl_ml.detection.train_segmentation",
                "--data", str(view_path), "--model", str(model_path),
                "--epochs", str(candidate["epochs"]), "--batch", str(training_batch),
                "--imgsz", str(candidate.get("imgsz", 640)), "--device", device, "--seed", str(seed),
                "--patience", str(int(candidate.get("patience", 20))),
                "--project", str(run_root), "--name", arm_dir.name,
            ]
        else:
            view_path = config_dir / f"{arm_id}_s{seed}.yaml"
            view = make_view(base, active, candidate, plan.get("recipe_profile", "inline-legacy"),
                             candidate_recipe_sha)
            view_path.write_text(yaml.safe_dump(view, sort_keys=False), encoding="utf8")
            training_batch = int(candidate.get("batch", batch))
            command = [sys.executable, "-u", "-m", "aidl_ml.detection.train", "--data", str(view_path),
                       "--model", str(model_path), "--mode", "partial", "--epochs", str(candidate["epochs"]),
                       "--batch", str(training_batch), "--imgsz", str(candidate.get("imgsz", 640)),
                       "--device", device, "--seed", str(seed),
                       "--patience", str(int(candidate.get("patience", 15))),
                       "--project", str(run_root), "--name", arm_dir.name]
            if check["derived_v2"]:
                command.append("--allow-derived-v2")
        if arm_state.get("status") in {"running", "failed"}:
            last = arm_dir / "weights/last.pt"
            if last.is_file() and segmentation_probe:
                command.append("--resume")
            elif last.is_file():
                command.extend(["--resume", str(last)])
        arm_state.update({"status": "running", "arm_id": arm_id, "parent_champion": parent_id,
                          "rank": arm.get("rank"), "parent_recipe_sha256": parent_recipe_sha,
                          "parent_recipe": parent_snapshot, "seed": seed,
                          "recipe_profile": plan.get("recipe_profile", "inline-legacy"),
                          "recipe_sha256": candidate_recipe_sha, "recipe": candidate,
                          "view_sha256": sha(view_path), "command": command,
                          "training_task": "segment" if segmentation_probe else "detect",
                          "training_batch": training_batch,
                          "started_utc": datetime.now(timezone.utc).isoformat()})
        state["arms"][arm_id] = arm_state
        write_json(session / "session.json", state)
        log_path = session / f"{arm_id}_s{seed}.log"
        print(
            f"START {arm_id}: task={arm_state['training_task']} epochs={candidate['epochs']} "
            f"batch={training_batch} seed={seed}",
            flush=True,
        )
        with log_path.open("a", encoding="utf8") as log:
            log.write(f"\n=== {datetime.now(timezone.utc).isoformat()} {command!r} ===\n")
            log.flush()
            env = os.environ.copy()
            env["PYTHONPATH"] = str(REPO / "ml/src") + os.pathsep + env.get("PYTHONPATH", "")
            process = subprocess.run(command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
        arm_state["exit_code"] = process.returncode
        arm_state["log"] = str(log_path)
        arm_state["run_dir"] = str(arm_dir)
        if process.returncode != 0:
            arm_state["status"] = "failed"
            arm_state["finished_utc"] = datetime.now(timezone.utc).isoformat()
            state["arms"][arm_id] = arm_state
            write_json(session / "session.json", state)
            write_summary(session, state, plan)
            print(f"FAILED {arm_id}; see {log_path}", flush=True)
            if arm["kind"] == "baseline":
                state["status"] = "failed_control_aborted_challengers"
                state["finished_utc"] = datetime.now(timezone.utc).isoformat()
                write_json(session / "session.json", state)
                write_summary(session, state, plan)
                print("Baseline failed; challengers were not run without a valid control.", flush=True)
                break
            if plan.get("stop_on_failure", False):
                state["status"] = "failed_challenger_aborted_queue"
                state["finished_utc"] = datetime.now(timezone.utc).isoformat()
                write_json(session / "session.json", state)
                write_summary(session, state, plan)
                print("Challenger failed; stop_on_failure is set, so the queue was not continued.", flush=True)
                break
            continue
        try:
            epoch, score = best_validation(arm_dir)
        except Exception as exc:
            arm_state.update({"status": "failed", "error": str(exc),
                              "finished_utc": datetime.now(timezone.utc).isoformat()})
            state["arms"][arm_id] = arm_state
            write_json(session / "session.json", state)
            write_summary(session, state, plan)
            print(f"FAILED {arm_id} metrics: {exc}; continuing", flush=True)
            if arm["kind"] == "baseline":
                state["status"] = "failed_control_aborted_challengers"
                state["finished_utc"] = datetime.now(timezone.utc).isoformat()
                write_json(session / "session.json", state)
                write_summary(session, state, plan)
                print("Baseline metrics failed; challengers were not run without a valid control.", flush=True)
                break
            if plan.get("stop_on_failure", False):
                state["status"] = "failed_challenger_metrics_aborted_queue"
                state["finished_utc"] = datetime.now(timezone.utc).isoformat()
                write_json(session / "session.json", state)
                write_summary(session, state, plan)
                print("Challenger metric collection failed; stop_on_failure is set.", flush=True)
                break
            continue
        arm_state.update({"status": "completed", "best_epoch": epoch, "validation_map50_95": score,
                          "finished_utc": datetime.now(timezone.utc).isoformat()})
        try:
            detailed = write_class_metrics(
                arm_dir, view_path, device, training_batch, arm_dir / "detailed_validation",
                imgsz=int(candidate.get("imgsz", 640)),
            )
            arm_state["validation_by_class"] = detailed
            presence_path = arm_dir / "image_presence_metrics.jsonl"
            if presence_path.is_file():
                presence = [json.loads(line) for line in presence_path.read_text(encoding="utf8").splitlines()
                            if line.strip()]
                matching = [row for row in presence if row.get("epoch") == epoch]
                if matching:
                    arm_state["image_presence_at_best_box_epoch"] = matching[-1]
                    arm_state["known_negative_confusion_counts"] = {
                        name: {key: values.get(key, 0) for key in ("fp", "tn")}
                        for name, values in matching[-1].get("classes", {}).items()}
            arm_state["contact_sheet_paths"] = []
        except Exception as exc:
            arm_state["validation_detail_error"] = str(exc)
        if segmentation_probe:
            arm_state["matched_segmentation_control_id"] = (
                "seg-rectangle-target-control" if arm_id == "seg-native-mask-polygon-targets" else None
            )
            paired_score = state["arms"].get("seg-rectangle-target-control", {}).get("validation_map50_95")
            if paired_score is not None:
                arm_state["delta_vs_matched_segmentation_control"] = score - float(paired_score)
            champion_score = state["arms"].get(control_id, {}).get("validation_map50_95")
        elif fixed_control and arm["kind"] != "baseline":
            control_score = state["arms"].get(control_id, {}).get("validation_map50_95")
            if control_score is None:
                raise RuntimeError("Fixed-control challenger completed before its control arm")
            champion_score = float(control_score)
        else:
            champion_score = state["champion"]["validation_map50_95"] if state.get("champion") else None
        min_delta = float(plan["promotion"].get("minimum_screen_improvement", 0.01))
        promoted = (not segmentation_probe and
                    (arm["kind"] == "baseline" or champion_score is None or
                     score > champion_score + min_delta))
        arm_state["promoted"] = promoted
        if segmentation_probe:
            arm_state["promotion_reason"] = (
                "paired YOLO-seg architecture probe; not eligible to replace the six-class detector"
            )
        elif promoted:
            if arm["kind"] == "baseline":
                arm_state["promotion_reason"] = "fixed 20-epoch reference control"
            else:
                comparison = " over fixed control" if fixed_control else " over champion"
                arm_state["promotion_reason"] = (
                    f"higher validation box mAP50-95 by more than {min_delta:.3f}{comparison}; "
                    "provisional one-seed screen"
                )
            if not state.get("champion") or score > state["champion"]["validation_map50_95"]:
                state["champion"] = {"arm_id": arm_id, "recipe": candidate, "validation_map50_95": score,
                                     "best_epoch": epoch, "checkpoint": str(arm_dir / "weights/best.pt"),
                                     "confirmation": "pending multi-seed confirmation"}
                if not fixed_control:
                    recipe = candidate
        else:
            reference_name = "fixed control" if fixed_control else "champion"
            arm_state["promotion_reason"] = (
                f"did not exceed {reference_name} by the {min_delta:.3f} screening margin"
            )
        state["arms"][arm_id] = arm_state
        write_json(session / "session.json", state)
        append_promotion_event(session, arm_state)
        write_summary(session, state, plan)
        print(f"DONE {arm_id}: val mAP50-95={score:.4f}, best epoch={epoch}, promoted={promoted}", flush=True)

    if state.get("champion"):
        champ = state["champion"]
        try:
            report_dir = session / "final_validation"
            if not (report_dir / "class_metrics.json").is_file():
                report = write_class_metrics(Path(champ["checkpoint"]).parent.parent,
                    config_dir / f"{champ['arm_id']}_s{seed}.yaml", device, batch, report_dir,
                    imgsz=int(champ["recipe"].get("imgsz", 640)))
                champ["validation_class_metrics"] = report
            error_bank_path = report_dir / "error_bank" / "error_bank.json"
            existing_error_bank = (json.loads(error_bank_path.read_text(encoding="utf8"))
                                   if error_bank_path.is_file() else {})
            if "source_positive_slice_metrics" not in existing_error_bank:
                errors = write_error_bank(Path(champ["checkpoint"]),
                    config_dir / f"{champ['arm_id']}_s{seed}.yaml", device, batch,
                    report_dir / "error_bank", imgsz=int(champ["recipe"].get("imgsz", 640)))
                champ["known_box_errors_at_conf_0_25_iou_0_50"] = errors["counts"]
                champ["source_positive_slice_metrics"] = errors["source_positive_slice_metrics"]
                champ["contact_sheet_paths"] = errors["contact_sheets"]
                state["arms"][champ["arm_id"]]["known_box_errors_at_conf_0_25_iou_0_50"] = errors["counts"]
                state["arms"][champ["arm_id"]]["source_positive_slice_metrics"] = (
                    errors["source_positive_slice_metrics"])
                state["arms"][champ["arm_id"]]["contact_sheet_paths"] = errors["contact_sheets"]
            state["champion"] = champ
        except Exception as exc:
            state["final_validation_error"] = str(exc)
        state["finished_utc"] = datetime.now(timezone.utc).isoformat()
        state["status"] = ("screen_complete_confirmation_pending"
                           if plan.get("confirmation_required", True) else "completed")
        write_json(session / "session.json", state)
        write_summary(session, state, plan)
    else:
        state["finished_utc"] = datetime.now(timezone.utc).isoformat()
        if state.get("status") != "failed_control_aborted_challengers":
            state["status"] = "failed_no_champion"
        write_json(session / "session.json", state)
    print(f"Session state: {session / 'session.json'}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True, help="Unique or existing resumable session directory")
    parser.add_argument("--plan", type=Path, default=PLAN, help="Challenge plan YAML")
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch", type=int, help="Override the batch stored in the named recipe")
    parser.add_argument("--preflight-only", action="store_true", help="Validate data, model, GPU and disk without training")
    args = parser.parse_args()
    session = args.session if args.session.is_absolute() else REPO / args.session
    session = session.resolve()
    plan_path = args.plan if args.plan.is_absolute() else REPO / args.plan
    plan_path = plan_path.resolve()
    session.parent.mkdir(parents=True, exist_ok=True)
    if args.preflight_only:
        check = preflight(session, args.device, args.batch, plan_path)
        print(json.dumps({"status": "preflight_passed", "dataset": check["checked_export"],
                          "training_environment": check["environment"]}, indent=2), flush=True)
        return 0
    lock = session.parent / (session.name + ".lock")
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            lock_text = lock.read_text(encoding="utf8")
            owner_pid = int(lock_text.split("=", 1)[1].strip())
        except (OSError, ValueError, IndexError):
            raise SystemExit(f"Lock file {lock} is unreadable; refusing to risk two trainers")
        if process_is_alive(owner_pid):
            raise SystemExit(f"Another challenge runner is active as PID {owner_pid}; refusing a duplicate run")
        lock.unlink()
        try:
            descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise SystemExit(f"Another process claimed {lock} while clearing a stale lock")
    try:
        os.write(descriptor, f"pid={os.getpid()}\n".encode())
        os.close(descriptor)
        return run(session, args.device, args.seed, args.batch, plan_path)
    finally:
        try:
            lock.unlink()
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
