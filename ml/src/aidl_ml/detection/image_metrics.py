"""Image-level multilabel agreement for a trained dental detector."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from aidl_ml.detection import CLASSES
from aidl_ml.detection.data import SOURCE_SCOPES, sha


def observed_source_scopes(provenance, split, class_names=None):
    """List classes actually exported for each source in this split."""
    class_names = list(CLASSES if class_names is None else class_names)
    observed = defaultdict(set)
    for row in provenance.values():
        if row["split"] == split:
            for annotation in row["source_annotations"]:
                observed[annotation["source"]].add(annotation["target"])
            if row.get("normal_control"):
                for source in row["sources"]:
                    observed[source].update(CLASSES)
    return {source: [c for c in class_names if c in targets] for source, targets in sorted(observed.items())}


def rates(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def summarize_images(records, confidence, source_scope=None, positive_only=False,
                     assume_unlabelled_negative=False, class_names=None):
    """Score image-class pairs, keeping out-of-scope pairs unknown."""
    if not 0 < confidence <= 1:
        raise ValueError("Confidence must be greater than zero and at most one")
    if positive_only and assume_unlabelled_negative:
        raise ValueError("Choose positive-only scoring or the closed-world proxy")
    class_names = list(CLASSES if class_names is None else class_names)
    classes = class_names if source_scope is None else [c for c in class_names if c in source_scope]
    counts = {c: Counter() for c in classes}
    seen = set()
    for record in records:
        ident = record["image_id"]
        if ident in seen:
            raise ValueError(f"Duplicate image: {ident}")
        seen.add(ident)
        positives = set(record["positive_classes"])
        scope = set(record["coverage_assumed"])
        scores = record["max_scores"]
        for cls in classes:
            predicted = scores.get(cls, 0) >= confidence
            c = counts[cls]
            if cls in positives:
                c["tp" if predicted else "fn"] += 1
            elif (cls in scope or assume_unlabelled_negative) and not positive_only:
                # A source scope is an assumption, so these are proxy negatives.
                c["fp" if predicted else "tn"] += 1
            else:
                c["unknown"] += 1
                c["unknown_predictions"] += int(predicted)
    per_class = {}
    for cls, c in counts.items():
        per_class[cls] = {k: c[k] for k in ("tp", "fp", "fn", "tn", "unknown", "unknown_predictions")}
        per_class[cls].update(rates(c["tp"], c["fp"], c["fn"]))
        per_class[cls]["positive_images"] = c["tp"] + c["fn"]
        per_class[cls]["assumed_negative_images"] = c["fp"] + c["tn"]
    total = sum(counts.values(), Counter())
    supported = [c for c in per_class.values() if c["positive_images"]]
    macro = {key: sum(c[key] for c in supported) / len(supported) if supported else 0.0
             for key in ("precision", "recall", "f1")}
    micro = rates(total["tp"], total["fp"], total["fn"])
    if positive_only:
        for row in [*per_class.values(), micro, macro]:
            row["precision"] = None
            row["f1"] = None
    interpretation = ("All unlabelled classes are treated as absent. This is a reference-agreement proxy; "
                      "unrecorded findings can count as false positives." if assume_unlabelled_negative else
                      "Positive-only references support recall. Unlabelled classes are unknown; "
                      "precision and F1 require negative evidence." if positive_only else
                      "Image-level reference agreement. Missing labels inside a source scope "
                      "are assumed negatives for these proxy metrics. Out-of-scope pairs are unknown "
                      "and excluded. A correct class anywhere in the image counts as a match.")
    return {"images": len(seen), "confidence": confidence, "classes": per_class,
            "micro": micro, "macro": macro,
            "macro_classes": len(supported),
            "interpretation": interpretation}


def normal_control_scoped_classification(records, confidence, class_names=None):
    """Score image presence from labeled positives plus complete normal controls."""
    class_names = list(CLASSES if class_names is None else class_names)
    controls = [r for r in records if r.get("normal_control")]
    if not controls:
        return None
    classes, totals = {}, Counter()
    for cls in class_names:
        positives = [r for r in records if cls in r["positive_classes"]]
        if not positives:
            classes[cls] = {"positive_images": 0, "normal_control_negatives": len(controls),
                            "precision": None, "recall": None, "f1": None}
            continue
        tp = sum(r["max_scores"].get(cls, 0.0) >= confidence for r in positives)
        fn = len(positives) - tp
        fp = sum(r["max_scores"].get(cls, 0.0) >= confidence for r in controls)
        tn = len(controls) - fp
        values = rates(tp, fp, fn)
        classes[cls] = {"positive_images": len(positives), "normal_control_negatives": len(controls),
                        "tp": tp, "fp": fp, "fn": fn, "tn": tn, **values}
        totals.update(tp=tp, fp=fp, fn=fn, tn=tn)
    scored = [row["f1"] for row in classes.values() if row["f1"] is not None]
    micro = rates(totals["tp"], totals["fp"], totals["fn"])
    return {"confidence": confidence, "negative_population": "complete normal controls only",
            "classes": classes, "macro_f1": sum(scored) / len(scored) if scored else None,
            "macro_classes": len(scored), "micro": micro}


def image_records(model, dataset, split, confidence, device, imgsz, batch):
    config = yaml.safe_load(dataset.read_text(encoding="utf8"))
    root = Path(config["path"]).resolve()
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf8"))
    location = (root / config[split]).resolve()
    if location.is_dir():
        paths = sorted(p for p in location.iterdir() if p.is_file())
    else:
        paths = [Path(p).resolve() for p in location.read_text(encoding="utf8").splitlines() if p]
    assigned = "valid" if split == "val" else split
    expected = {p.stem for p in paths}
    if len(expected) != len(paths) or any(provenance.get(p.stem, {}).get("split") != assigned for p in paths):
        raise ValueError("Duplicate or misplaced evaluation image")
    seen = set()
    results = model.predict(source=str(location), stream=True, conf=confidence, device=device,
                            imgsz=imgsz, batch=batch, iou=0.7, max_det=300,
                            agnostic_nms=False, augment=False, verbose=False, save=False)
    for result in results:
        ident = Path(result.path).stem
        if ident not in expected or ident in seen:
            raise ValueError("Unexpected or duplicate prediction")
        seen.add(ident)
        row = provenance[ident]
        scores = {}
        if result.boxes is not None:
            for cls_index, score in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist()):
                cls = model.names[int(cls_index)]
                scores[cls] = max(scores.get(cls, 0.0), float(score))
        yield {"image_id": ident, "positive_classes": sorted({a["target"] for a in row["source_annotations"]}),
               "coverage_assumed": row["coverage_assumed"], "sources": row["sources"],
               "normal_control": bool(row.get("normal_control")), "max_scores": scores}
    if seen != expected:
        raise ValueError("Predictions did not cover the requested split")


def evaluate_images(model, checkpoint, dataset, split, output, confidence, device, imgsz, batch, by_source=False):
    if not 0 < confidence <= 1:
        raise ValueError("Confidence must be greater than zero and at most one")
    class_names = [model.names[index] for index in range(len(model.names))]
    if (not class_names or len(set(class_names)) != len(class_names)
            or class_names != [name for name in CLASSES if name in class_names]):
        raise ValueError("Unexpected checkpoint classes")
    output.mkdir(parents=True, exist_ok=False)
    from aidl_ml.detection.dataset_export import POLICY, V2_POLICY
    config = yaml.safe_load(dataset.read_text(encoding="utf8"))
    root = Path(config["path"])
    export = json.loads((root / "export.json").read_text(encoding="utf8"))
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf8"))
    positive_only = export.get("policy") in {POLICY, V2_POLICY}
    records = []
    with (output / "image_predictions.jsonl").open("w", encoding="utf8") as stream:
        for record in image_records(model, dataset, split, confidence, device, imgsz, batch):
            records.append(record)
            stream.write(json.dumps(record) + "\n")
    report = {"split": split, "checkpoint_sha256": sha(checkpoint), "dataset_sha256": sha(dataset),
              "confidence": confidence, "imgsz": imgsz,
              "active_classes": class_names,
              "overall": summarize_images(records, confidence, positive_only=positive_only,
                                          class_names=class_names),
              "sources": {}}
    controls = [r for r in records if r.get("normal_control")]
    if controls:
        per_class = {c: {"false_alarm_images": sum(r["max_scores"].get(c, 0.0) >= confidence for r in controls),
                         "false_alarm_rate": sum(r["max_scores"].get(c, 0.0) >= confidence for r in controls) / len(controls)}
                     for c in class_names}
        any_false_alarm = sum(any(r["max_scores"].get(c, 0.0) >= confidence for c in class_names)
                              for r in controls)
        report["normal_controls"] = {"images": len(controls), "images_with_any_disease_prediction": any_false_alarm,
                                      "any_disease_false_alarm_rate": any_false_alarm / len(controls),
                                      "per_class": per_class}
        if export.get("policy") == V2_POLICY:
            report["normal_control_scoped_image_classification"] = normal_control_scoped_classification(
                records, confidence, class_names)
    if positive_only:
        report["manifest_sha256"] = export["files_sha256"]["manifest.jsonl"]
        report["closed_world_proxy"] = summarize_images(
            records, confidence, assume_unlabelled_negative=True, class_names=class_names)
    if by_source:
        assigned = "valid" if split == "val" else split
        scopes = (observed_source_scopes(provenance, assigned, class_names)
                  if positive_only else SOURCE_SCOPES)
        sources = scopes if by_source is True else {s: scopes[s] for s in by_source if s in scopes}
        report["source_scope_basis"] = "Classes in exported boxes for each source and split" if positive_only else "Historical source scopes"
        for source, scope in sources.items():
            selected = [r for r in records if source in r["sources"]]
            if selected:
                report["sources"][source] = summarize_images(selected, confidence, scope, positive_only)
    (output / "image_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/detection/dental_canonical/dataset.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--confirm-final-test", action="store_true")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--by-source", action="store_true")
    args = parser.parse_args()
    if args.split == "test" and not args.confirm_final_test:
        parser.error("Test evaluation requires --confirm-final-test after model selection")
    from ultralytics import YOLO
    from aidl_ml.detection.dataset_export import (
        OFFICIAL_ROOT, OFFICIAL_V2_ROOT, POLICY, V2_POLICY, validate_export,
    )
    from aidl_ml.detection.checkpoint_provenance import verify_checkpoint
    config = yaml.safe_load(args.data.read_text(encoding="utf8"))
    root = Path(config["path"]).resolve()
    export = json.loads((root / "export.json").read_text(encoding="utf8"))
    policy = export.get("policy")
    expected_root = (OFFICIAL_ROOT if policy == POLICY else
                     OFFICIAL_V2_ROOT if policy == V2_POLICY else None)
    if expected_root is None or root != expected_root.resolve() or args.data.resolve() != root / "dataset.yaml":
        raise ValueError("Use the frozen canonical dataset.yaml")
    validate_export(root)
    verify_checkpoint(args.checkpoint)
    report = evaluate_images(YOLO(str(args.checkpoint)), args.checkpoint, args.data, args.split,
                             args.output, args.confidence, args.device, args.imgsz, args.batch, args.by_source)
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    main()
