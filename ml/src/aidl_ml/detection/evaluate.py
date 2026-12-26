"""Evaluate a trusted checkpoint on validation or an explicitly final test."""

import argparse
import json
import time
from pathlib import Path

import yaml

from aidl_ml.detection import CLASSES
from aidl_ml.detection.train import digest


def summarize(metrics, class_names=CLASSES):
    box = metrics.box
    rows = {}
    for pos, index in enumerate(box.ap_class_index):
        precision, recall = float(box.p[pos]), float(box.r[pos])
        rows[class_names[int(index)]] = {
            "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "ap50": float(box.ap50[pos]), "ap50_95": float(box.ap[pos])}
        if metrics.nt_per_class is not None:
            rows[class_names[int(index)]]["reference_boxes"] = int(metrics.nt_per_class[int(index)])
    return {"precision": float(box.mp), "recall": float(box.mr),
            "macro_f1": sum(r["f1"] for r in rows.values()) / len(rows) if rows else 0.0,
            "f1_operating_point": "Ultralytics validation operating point",
            "map50": float(box.map50), "map50_95": float(box.map), "classes": rows}


def load_frozen_dataset(dataset):
    """Load only a dataset whose path and lock identify an official frozen view."""
    config = yaml.safe_load(dataset.read_text(encoding="utf8"))
    root = Path(config["path"]).resolve()
    export_path = root / "export.json"
    from aidl_ml.detection.dataset_export import (
        OFFICIAL_ROOT, OFFICIAL_V2_ROOT, OFFICIAL_V2_1_ROOT, POLICY, V2_POLICY, validate_export,
    )
    from aidl_ml.detection.checkpoint_provenance import V2_1_POLICY, _verify_v2_1_lock

    export = json.loads(export_path.read_text(encoding="utf8")) if export_path.exists() else {}
    policy = export.get("policy")
    expected_root = (OFFICIAL_ROOT if policy == POLICY else
                     OFFICIAL_V2_1_ROOT if policy == V2_POLICY and export.get("dataset_version") == "2.1" else
                     OFFICIAL_V2_ROOT if policy == V2_POLICY else
                     OFFICIAL_V2_1_ROOT if policy == V2_1_POLICY else None)
    if (expected_root is None or root != expected_root.resolve()
            or dataset.resolve() != root / "dataset.yaml"):
        raise ValueError("Use the exact frozen V1, V2 or locked V2.1 dataset.yaml")
    validate_export(root)
    if policy == V2_1_POLICY or (policy == V2_POLICY and export.get("dataset_version") == "2.1"):
        _verify_v2_1_lock()
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf8"))
    return config, root, export, provenance


def evaluate(checkpoint, dataset, split, output, device, imgsz, batch, by_source,
             image_level=True, image_confidence=0.25):
    from ultralytics import YOLO

    config, root, export, provenance = load_frozen_dataset(dataset)
    policy = export["policy"]
    from aidl_ml.detection.dataset_export import POLICY, V2_POLICY
    if by_source and by_source is not True:
        known = {source for row in provenance.values() for source in row["sources"]}
        if set(by_source) - known:
            raise ValueError(f"Unknown sources requested: {sorted(set(by_source) - known)}")
    from aidl_ml.detection.checkpoint_provenance import verify_checkpoint
    verify_checkpoint(checkpoint)
    if list(config["names"]) != list(CLASSES):
        raise ValueError("Unexpected frozen dataset class order")
    output.mkdir(parents=True, exist_ok=False)
    model = YOLO(str(checkpoint))
    active_classes = [model.names[index] for index in range(len(model.names))]
    if (not active_classes or len(set(active_classes)) != len(active_classes)
            or active_classes != [name for name in CLASSES if name in active_classes]):
        raise ValueError("Unexpected checkpoint classes")
    if not set(active_classes).issubset(set(config["names"])):
        raise ValueError("Checkpoint classes are not present in the frozen dataset")
    scoring_config = dict(config)
    scoring_config["names"] = active_classes
    scoring_config["nc"] = len(active_classes)
    scoring_dataset = output / "active_class_dataset.yaml"
    scoring_dataset.write_text(yaml.safe_dump(scoring_config, sort_keys=False), encoding="utf8")
    started = time.monotonic()

    def validate(data, name, classes=None, plots=False):
        from aidl_ml.detection.label_view import use_label_view
        with use_label_view(data):
            return model.val(data=str(data.resolve()), split=split, device=device, imgsz=imgsz, augment=False,
                             batch=batch, workers=0, classes=classes, plots=plots,
                             project=str(output.resolve()), name=name, exist_ok=True, verbose=False)

    metrics = validate(scoring_dataset, "overall", plots=True)
    report = {"split": split, "imgsz": imgsz, "batch": batch, "device": device,
              "active_classes": active_classes,
              "image_confidence": image_confidence if image_level else None,
              "checkpoint_sha256": digest(checkpoint), "dataset_sha256": digest(dataset),
              "overall": summarize(metrics, active_classes), "sources": {},
              "limitations": "Metrics use available boxes. Missing annotations can appear as false positives. Source subsets may share images."}
    if export.get("policy") in {POLICY, V2_POLICY}:
        report["manifest_sha256"] = export["files_sha256"]["manifest.jsonl"]
        report["provenance_sha256"] = export["files_sha256"]["provenance.json"]
    confusion = getattr(getattr(metrics, "confusion_matrix", None), "matrix", None)
    if confusion is not None:
        report["confusion_matrix"] = confusion.tolist()
    if by_source:
        from aidl_ml.detection.image_metrics import observed_source_scopes
        location = root / config[split]
        images = sorted(location.iterdir()) if location.is_dir() else [
            Path(line) for line in location.read_text(encoding="utf8").splitlines() if line]
        scopes = observed_source_scopes(provenance, "valid" if split == "val" else split, active_classes)
        sources = scopes if by_source is True else {s: scopes[s] for s in by_source if s in scopes}
        report["source_scope_basis"] = "Classes in exported boxes for each source and split"
        if by_source is not True:
            report["sources_without_boxes_in_split"] = sorted(set(by_source) - set(scopes))
        for source, scope in sources.items():
            selected = [p for p in images if source in provenance[p.stem]["sources"]]
            if not selected:
                continue
            listing = output / (source + ".txt")
            listing.write_text("\n".join(p.as_posix() for p in selected) + "\n", encoding="utf8")
            scoped = dict(scoring_config)
            scoped[split] = listing.resolve().as_posix()
            scoped_yaml = output / (source + ".yaml")
            scoped_yaml.write_text(yaml.safe_dump(scoped, sort_keys=False), encoding="utf8")
            indexes = [active_classes.index(c) for c in scope]
            result = validate(scoped_yaml, source, classes=indexes)
            report["sources"][source] = {"images": len(selected), "observed_scope": scope,
                                         "metrics": summarize(result, active_classes)}
    if image_level:
        from aidl_ml.detection.image_metrics import evaluate_images
        image_report = evaluate_images(model, checkpoint, dataset, split, output / "image_level",
                                       image_confidence, device, imgsz, batch, by_source)
        report["image_level"] = image_report["overall"]
        if "normal_controls" in image_report:
            report["normal_controls"] = image_report["normal_controls"]
        if "normal_control_scoped_image_classification" in image_report:
            report["normal_control_scoped_image_classification"] = image_report[
                "normal_control_scoped_image_classification"]
        if "closed_world_proxy" in image_report:
            report["image_level_closed_world_proxy"] = image_report["closed_world_proxy"]
    report["elapsed_seconds"] = round(time.monotonic() - started, 2)
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data/detection/dental_canonical/dataset.yaml"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--confirm-final-test", action="store_true")
    p.add_argument("--by-source", action="store_true")
    p.add_argument("--source", action="append",
                   help="Evaluate only these source subsets")
    p.add_argument("--device", default="0")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--image-confidence", type=float, default=0.25)
    p.add_argument("--skip-image-level", action="store_true")
    args = p.parse_args()
    if args.split == "test" and not args.confirm_final_test:
        p.error("Test evaluation requires --confirm-final-test after model selection")
    evaluate(args.checkpoint, args.data, args.split, args.output, args.device, args.imgsz,
             args.batch, args.source or args.by_source, not args.skip_image_level, args.image_confidence)


if __name__ == "__main__":
    main()
