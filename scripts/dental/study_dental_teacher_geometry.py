"""Compare original and teacher-proposed boxes on a source-excluded student pilot.

The teacher has seen canonical training sources. Its proposals are exploratory
and never change the frozen manifest. ODS is excluded from student training.
"""

import argparse
import hashlib
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import yaml
from aidl_ml.detection import CLASSES
from aidl_ml.detection.checkpoint_provenance import verify_checkpoint
from aidl_ml.detection.data import sha
from aidl_ml.detection.dataset_export import OFFICIAL_ROOT, validate_export
from aidl_ml.detection.diagnostics import match_boxes
from aidl_ml.detection.label_harmonization import (
    LOCAL_CLASSES,
    local_annotations,
    same_target_evidence,
)
from experiment_dental_localization import PRETRAINED_SHA, local_line, local_metrics
from ultralytics import YOLO
from ultralytics.data import dataset as dataset_module

TEACHER = Path("ml/checkpoints/toothpic_detector/best.pt")
INITIAL = Path("ml/checkpoints/yolo11/yolo11s.pt")
HELD = "ods"


def rank(ident):
    return hashlib.sha256(f"42:{ident}".encode()).digest()


def unique_boxes(annotations):
    """Keep distinct instances while removing repeated aligned source records."""
    seen, result = set(), []
    for annotation in annotations:
        key = (annotation["target"], tuple(annotation["box"]))
        if key not in seen:
            seen.add(key)
            result.append(annotation)
    return result


def load_views(root):
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf8"))
    rows = []
    with (root / "manifest.jsonl").open(encoding="utf8") as f:
        for r in map(json.loads, f):
            if r.get("status") != "accepted" or r["split"] not in ("train", "valid"):
                continue
            p = provenance[r["image_id"]]
            ods = [e for a in r["annotations"] if a["target"] in LOCAL_CLASSES
                   for e in same_target_evidence(a) if e.get("source") == HELD]
            rows.append({"id": r["image_id"], "group": r["split_group_id"], "split": r["split"],
                         "source": r["primary_source"], "sources": p["sources"], "path": p["image_path"],
                         "original": local_annotations(r["annotations"]),
                         "reference": [a for a in r["annotations"] if a["target"] in LOCAL_CLASSES],
                         "ods_reference": unique_boxes(ods)})
    held_groups = {r["group"] for r in rows if HELD in r["sources"]}
    pool = [r for r in rows if r["split"] == "train" and r["group"] not in held_groups
            and r["original"] is not None]
    valid = [r for r in rows if r["split"] == "valid" and r["group"] not in held_groups]
    challenge = [r for r in rows if r["split"] == "valid" and HELD in r["sources"]]
    if {r["group"] for r in pool} & {r["group"] for r in valid + challenge}:
        raise ValueError("Training family crosses evaluation")
    return pool, valid, challenge


def select_training(pool, limit=1200):
    """Cap source contributions and retain a small weak-background sample."""
    by_source, background = defaultdict(list), []
    for row in sorted(pool, key=lambda r: rank(r["id"])):
        if row["original"]:
            by_source[row["source"]].append(row)
        else:
            background.append(row)
    selected, groups = [], set()
    queues = [by_source[s][:400] for s in sorted(by_source)]
    for step in range(max(map(len, queues), default=0)):
        for queue in queues:
            if step < len(queue) and queue[step]["group"] not in groups:
                row = queue[step]
                selected.append(row)
                groups.add(row["group"])
                if len(selected) >= limit * 4 // 5:
                    break
        if len(selected) >= limit * 4 // 5:
            break
    for row in background:
        if len(selected) >= limit:
            break
        if row["group"] not in groups:
            selected.append(row)
            groups.add(row["group"])
    return sorted(selected, key=lambda r: r["id"])


def proposals(rows, checkpoint, device):
    verify_checkpoint(checkpoint)
    model = YOLO(str(checkpoint))
    if list(model.names.values()) != list(CLASSES):
        raise ValueError("Unexpected teacher classes")
    revised, records = {}, []
    for start in range(0, len(rows), 4):
        batch = rows[start:start+4]
        results = model.predict([r["path"] for r in batch], device=device, imgsz=640, conf=.35,
                                iou=.5, max_det=1000, augment=False, verbose=False, save=False)
        for row, result in zip(batch, results, strict=True):
            pred = [{"target": CLASSES[int(c)], "box": b, "score": float(s)} for c, b, s in
                    zip(result.boxes.cls.tolist(), result.boxes.xyxyn.tolist(), result.boxes.conf.tolist())
                    if CLASSES[int(c)] in LOCAL_CLASSES]
            matches, _, _ = match_boxes(row["original"], pred, threshold=.2)
            boxes = [dict(a) for a in row["original"]]
            for ai, pi, overlap in matches:
                a, p = boxes[ai], pred[pi]
                records.append({"image_id": row["id"], "source": a["source"], "class": a["target"],
                                "original": a["box"], "candidate": p["box"], "score": p["score"], "iou": overlap})
                boxes[ai] = {**a, "box": p["box"]}
            revised[row["id"]] = boxes
    return revised, records


def write_view(root, train, valid, challenge, revised, mode):
    root.mkdir(parents=True)
    labels = {}
    for split, items in (("train", train), ("valid", valid), ("challenge", challenge)):
        paths = []
        for row in items:
            path = Path(row["path"]).resolve()
            boxes = (revised[row["id"]] if split == "train" and mode == "teacher" else
                     row["original"] if split == "train" else
                     row["ods_reference"] if split == "challenge" else row["reference"])
            label = root / (row["id"] + ".txt")
            label.write_text("\n".join(map(local_line, boxes)) + ("\n" if boxes else ""), encoding="utf8")
            labels[path] = str(label)
            paths.append(path.as_posix())
        (root / (split + ".txt")).write_text("\n".join(paths) + "\n", encoding="utf8")
    config = {"path": root.as_posix(), "train": "train.txt", "val": "valid.txt", "test": "challenge.txt",
              "names": list(LOCAL_CLASSES)}
    data = root / "dataset.yaml"
    data.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf8")
    return data, labels


def run(output, device, epochs, batch, limit):
    if output.exists():
        raise FileExistsError(output)
    if sha(INITIAL) != PRETRAINED_SHA:
        raise ValueError("Unexpected initial checkpoint")
    validate_export(OFFICIAL_ROOT, verify_images=False)
    pool, valid, challenge = load_views(OFFICIAL_ROOT)
    train = select_training(pool, limit)
    output.mkdir(parents=True)
    revised, records = proposals(train, TEACHER, device)
    with (output / "proposals.jsonl").open("w", encoding="utf8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    results = {}
    with tempfile.TemporaryDirectory(prefix="dental_teacher_geometry_") as tmp:
        for mode in ("original", "teacher"):
            data, labels = write_view(Path(tmp) / mode, train, valid, challenge, revised, mode)

            def label_paths(paths, labels=labels):
                return [labels[Path(p).resolve()] for p in paths]

            with patch.object(dataset_module, "img2label_paths", side_effect=label_paths):
                model = YOLO(str(INITIAL))
                model.train(data=str(data), epochs=epochs, batch=batch, imgsz=640, device=device, seed=42,
                            patience=epochs, workers=0, cache="ram", optimizer="AdamW", lr0=.0005, lrf=.2,
                            warmup_epochs=1,
                            deterministic=True, mosaic=0, mixup=0, copy_paste=0, close_mosaic=0,
                            hsv_h=0, hsv_s=0, hsv_v=0, degrees=0, translate=.1, scale=.5, shear=0,
                            perspective=0, flipud=0, fliplr=.5, plots=False,
                            project=str(output.resolve()), name=mode)
                checkpoint = Path(model.trainer.best)
                best = YOLO(str(checkpoint))
                scores = {}
                for split in ("val", "test"):
                    metrics = best.val(data=str(data), split=split, device=device, imgsz=640, batch=batch, workers=0,
                                       augment=False, plots=False, project=str(Path(tmp).resolve()),
                                       name=mode+"_"+split, exist_ok=True, verbose=False)
                    scores["non_ods_validation" if split == "val" else "ods_challenge"] = local_metrics(metrics)
                results[mode] = {"checkpoint_sha256": sha(checkpoint), "scores": scores}
    report = {"manifest_sha256": sha(OFFICIAL_ROOT / "manifest.jsonl"), "teacher_sha256": sha(TEACHER),
              "script_sha256": sha(Path(__file__)),
              "initial_sha256": PRETRAINED_SHA, "seed": 42, "epochs": epochs, "batch": batch,
              "training_limit": limit,
              "train_images": len(train), "train_sources": dict(Counter(r["source"] for r in train)),
              "validation_images": len(valid), "ods_challenge_images": len(challenge),
              "teacher_replacements": len(records), "replacements_by_class": dict(Counter(r["class"] for r in records)),
              "runs": results, "notes": "Student excludes ODS families. The teacher was trained on the canonical "
                       "training sources, including ODS. ODS challenge references retain source geometry. "
                       "Teacher boxes are proposals and have no independent clinical verification. "
                       "Background-only training images may contain unlabelled findings."}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps({k: v["scores"]["ods_challenge"]["map50_95"] for k, v in results.items()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--limit", type=int, default=1200)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1 or args.limit < 5:
        parser.error("Epochs and batch must be positive, and limit must be at least 5")
    run(args.output, args.device, args.epochs, args.batch, args.limit)


if __name__ == "__main__":
    main()
