"""Select image-level thresholds on validation and evaluate a frozen choice once."""

import argparse
import csv
import json
import math
import os
import tempfile
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import yaml

from aidl_ml.detection import CLASSES
from aidl_ml.detection.agreement_split import validate_view
from aidl_ml.detection.data import sha
from aidl_ml.detection.image_metrics import image_records

FLOOR = 0.01
BASELINE = 0.25
GRID = tuple(i / 100 for i in range(1, 101))
INFERENCE = {"nms_iou": 0.5, "max_det": 1000, "agnostic_nms": False, "augment": False}


def class_score(records, cls, threshold):
    """Unknown image-class pairs never contribute to TP, FP, FN or TN."""
    if cls not in CLASSES or not FLOOR <= threshold <= 1:
        raise ValueError("Invalid class or threshold")
    counts = Counter()
    for row in records:
        predicted = (row["max_scores"].get(cls) or 0) >= threshold
        if cls in row["positive_classes"]:
            counts["tp" if predicted else "fn"] += 1
        elif cls in row["coverage_assumed"]:
            counts["fp" if predicted else "tn"] += 1
        else:
            counts["unknown"] += 1
            counts["unknown_predictions"] += int(predicted)
    return count_rates(counts)


def count_rates(counts):
    tp, fp, fn = (counts[k] for k in ("tp", "fp", "fn"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {**{k: counts[k] for k in ("tp", "fp", "fn", "tn", "unknown", "unknown_predictions")},
            "precision": precision, "recall": recall,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            "f2": 5 * tp / (5 * tp + 4 * fn + fp) if 5 * tp + 4 * fn + fp else 0.0}


def score_thresholds(records, thresholds):
    if set(thresholds) != set(CLASSES):
        raise ValueError("Thresholds must cover every class")
    classes = {cls: class_score(records, cls, thresholds[cls]) for cls in CLASSES}
    total = Counter()
    for row in classes.values():
        total.update({k: row[k] for k in ("tp", "fp", "fn", "tn", "unknown", "unknown_predictions")})
    supported = [r for r in classes.values() if r["tp"] + r["fn"]]
    macro = {k: sum(r[k] for r in supported) / len(supported) if supported else 0.0
             for k in ("precision", "recall", "f1", "f2")}
    return {"images": len(records), "classes": classes, "micro": count_rates(total),
            "macro": macro, "macro_classes": len(supported)}


def sweep(records):
    rows = []
    chosen = {"f1": {}, "f2": {}}
    for cls in CLASSES:
        candidates = [{"class": cls, "threshold": t, **class_score(records, cls, t)} for t in GRID]
        rows.extend(candidates)
        for objective in chosen:
            # Equal scores favor the higher threshold. No supported positives
            # or no achievable true positives falls back to the fixed baseline.
            best = max(candidates, key=lambda r: (r[objective], r["threshold"]))
            chosen[objective][cls] = best["threshold"] if best[objective] > 0 else BASELINE
    return chosen, rows


def normalize(row):
    scores = row["max_scores"]
    if not set(scores).issubset(CLASSES):
        raise ValueError("Unexpected predicted class")
    for score in scores.values():
        if score is not None and (not isinstance(score, (float, int)) or not math.isfinite(score)
                                  or not FLOOR <= score <= 1):
            raise ValueError("Invalid confidence score")
    if not set(row["positive_classes"]).issubset(CLASSES) or not set(row["coverage_assumed"]).issubset(CLASSES):
        raise ValueError("Unexpected reference class")
    return {**row, "max_scores": {cls: scores.get(cls) for cls in CLASSES}}


def read_validation(predictions, dataset):
    config = yaml.safe_load(dataset.read_text(encoding="utf8"))
    root = Path(config["path"]).resolve()
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf8"))
    records, seen = [], set()
    with predictions.open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            row = normalize(row)
            ident = row["image_id"]
            ref = provenance.get(ident)
            if ident in seen or not ref or ref["split"] != "valid":
                raise ValueError("Duplicate or non-validation prediction")
            if (set(row["positive_classes"]) != {a["target"] for a in ref["source_annotations"]}
                    or set(row["coverage_assumed"]) != set(ref["coverage_assumed"])):
                raise ValueError("Validation reference changed")
            seen.add(ident)
            records.append(row)
    expected = {ident for ident, row in provenance.items() if row["split"] == "valid"}
    if seen != expected or not seen:
        raise ValueError("Incomplete validation predictions")
    return records


def dataset_hashes(dataset):
    config = yaml.safe_load(dataset.read_text(encoding="utf8"))
    root = Path(config["path"]).resolve()
    return {"dataset": sha(dataset), "export": sha(root / "export.json"),
            "provenance": sha(root / "provenance.json")}


def freeze(validation, checkpoint, dataset, output, objective="f2", device="0", batch=16):
    if output.exists():
        raise FileExistsError(output)
    if objective not in ("f1", "f2"):
        raise ValueError("Choose f1 or f2")
    from aidl_ml.detection.dataset_export import POLICY, validate_export
    config = yaml.safe_load(dataset.read_text(encoding="utf8"))
    root = Path(config["path"]).resolve()
    if json.loads((root / "export.json").read_text(encoding="utf8")).get("policy") == POLICY:
        validate_export(root)
        raise ValueError("Canonical references are positive-only. F1/F2 threshold selection needs negative evidence.")
    validate_view(dataset)
    report = json.loads((validation / "image_metrics.json").read_text(encoding="utf8"))
    if (report["split"] != "val" or report["confidence"] != FLOOR
            or report["checkpoint_sha256"] != sha(checkpoint) or report["dataset_sha256"] != sha(dataset)):
        raise ValueError("Validation inference does not match the frozen inputs")
    predictions = validation / "image_predictions.jsonl"
    records = read_validation(predictions, dataset)
    choices, rows = sweep(records)
    validation_report = {
        "fixed_0.25": score_thresholds(records, dict.fromkeys(CLASSES, BASELINE)),
        "f1_tuned": score_thresholds(records, choices["f1"]),
        "f2_tuned": score_thresholds(records, choices["f2"]),
        "thresholds": choices,
        "limitations": "Unknown pairs excluded. In-scope missing labels are assumed negatives.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=output.name + ".building-", dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        with (stage / "validation_sweep.csv").open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (stage / "validation_metrics.json").write_text(json.dumps(validation_report, indent=2), encoding="utf8")
        frozen = {"version": 1, "objective": objective, "thresholds": choices[objective],
                  "selection": "Per-class validation grid 0.01 to 1.00 by 0.01, highest threshold on ties. "
                               "Use 0.25 if no true positives are achievable.",
                  "checkpoint_sha256": sha(checkpoint), "dataset_hashes": dataset_hashes(dataset),
                  "validation_predictions_sha256": sha(predictions),
                  "validation_report_sha256": sha(stage / "validation_metrics.json"),
                  "sweep_sha256": sha(stage / "validation_sweep.csv"),
                  "inference": {"confidence_floor": FLOOR, "imgsz": report["imgsz"], "device": device,
                                "batch": batch, **INFERENCE, "ultralytics": version("ultralytics"),
                                "torch": version("torch")},
                  "frozen_utc": datetime.now(timezone.utc).isoformat()}
        (stage / "frozen.json").write_text(json.dumps(frozen, indent=2), encoding="utf8")
        os.replace(stage, output)
    # Store explicit per-class maxima locally. Null means no box survived the floor and NMS.
    scores = validation / "validation_scores.jsonl"
    content = "".join(json.dumps(r, sort_keys=True) + "\n" for r in records)
    if scores.exists():
        if scores.read_text(encoding="utf8") != content:
            raise ValueError("Existing validation scores differ")
    else:
        scores.write_text(content, encoding="utf8")
    return frozen


def test_once(frozen_path, checkpoint, dataset, output):
    frozen = json.loads(frozen_path.read_text(encoding="utf8"))
    if (frozen["version"] != 1 or frozen["checkpoint_sha256"] != sha(checkpoint)
            or frozen["dataset_hashes"] != dataset_hashes(dataset)):
        raise ValueError("Checkpoint or dataset differs from the frozen inputs")
    settings = frozen["inference"]
    if (settings["confidence_floor"] != FLOOR or any(settings[k] != v for k, v in INFERENCE.items())
            or settings["ultralytics"] != version("ultralytics") or settings["torch"] != version("torch")):
        raise ValueError("Inference settings or software versions changed")
    thresholds = frozen["thresholds"]
    if set(thresholds) != set(CLASSES) or any(not FLOOR <= t <= 1 for t in thresholds.values()):
        raise ValueError("Invalid frozen thresholds")
    validate_view(dataset)
    if output.exists():
        raise FileExistsError(output)
    # This durable lock prevents a second test run with the same frozen choice.
    lock = frozen_path.parent / "test_started.json"
    with lock.open("x", encoding="utf8") as stream:
        json.dump({"frozen_sha256": sha(frozen_path), "started_utc": datetime.now(timezone.utc).isoformat()}, stream, indent=2)
    output.mkdir(parents=True, exist_ok=False)
    from ultralytics import YOLO
    model = YOLO(str(checkpoint))
    if list(model.names.values()) != list(CLASSES):
        raise ValueError("Unexpected checkpoint classes")
    records = []
    with (output / "test_scores.jsonl").open("w", encoding="utf8") as stream:
        for row in image_records(model, dataset, "test", FLOOR, settings["device"], settings["imgsz"], settings["batch"]):
            row = normalize(row)
            records.append(row)
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    report = {"split": "test", "frozen_sha256": sha(frozen_path), "checkpoint_sha256": sha(checkpoint),
              "objective": frozen["objective"], "thresholds": thresholds,
              "fixed_0.25": score_thresholds(records, dict.fromkeys(CLASSES, BASELINE)),
              "frozen_tuned": score_thresholds(records, thresholds),
              "limitations": "Unknown pairs excluded. In-scope missing labels are assumed negatives."}
    temporary = output / "metrics.json.tmp"
    temporary.write_text(json.dumps(report, indent=2), encoding="utf8")
    temporary.replace(output / "metrics.json")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    select = commands.add_parser("freeze")
    select.add_argument("--validation", type=Path, required=True)
    select.add_argument("--output", type=Path, required=True)
    select.add_argument("--objective", choices=("f1", "f2"), default="f2")
    select.add_argument("--device", default="0")
    select.add_argument("--batch", type=int, default=16)
    test = commands.add_parser("test")
    test.add_argument("--frozen", type=Path, required=True)
    test.add_argument("--output", type=Path, required=True)
    for command in (select, test):
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--data", type=Path, default=Path("data/detection/v3_family_agreement/dataset.yaml"))
    args = parser.parse_args()
    if args.command == "freeze":
        result = freeze(args.validation, args.checkpoint, args.data, args.output, args.objective, args.device, args.batch)
        print(json.dumps({"objective": result["objective"], "thresholds": result["thresholds"]}, indent=2))
    else:
        result = test_once(args.frozen, args.checkpoint, args.data, args.output)
        print(json.dumps({"fixed": result["fixed_0.25"]["micro"], "tuned": result["frozen_tuned"]["micro"]}, indent=2))


if __name__ == "__main__":
    main()
