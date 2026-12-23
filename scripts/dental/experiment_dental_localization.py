"""Compare a source-selected local-box subset with mixed-source training.

Both runs use the same three output classes, validation photos and labels, and
number of training presentations. No canonical files are changed.
"""

import argparse
import hashlib
import json
import tempfile
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import yaml
from aidl_ml.detection.data import sha, yolo_line
from aidl_ml.detection.dataset_export import OFFICIAL_ROOT, validate_export
from aidl_ml.detection.label_harmonization import LOCAL_CLASSES, local_annotations
from ultralytics import YOLO
from ultralytics.data import dataset as dataset_module

PRETRAINED_SHA = "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"


def local_line(annotation):
    return f"{LOCAL_CLASSES.index(annotation['target'])} {yolo_line(annotation['target'], annotation['box']).split(' ', 1)[1]}"


def read_rows(root):
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf8"))
    rows = {"train": [], "valid": []}
    with (root / "manifest.jsonl").open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            if row.get("status") != "accepted" or row.get("split") not in rows:
                continue
            ident, annotations = row["image_id"], row["annotations"]
            rows[row["split"]].append({"id": ident, "group": row["split_group_id"],
                "path": provenance[ident]["image_path"],
                "mixed": [a for a in annotations if a["target"] in LOCAL_CLASSES],
                "gold": local_annotations(annotations)})
    if {r["group"] for r in rows["train"]} & {r["group"] for r in rows["valid"]}:
        raise ValueError("A photo family crosses train and validation")
    for items in rows.values():
        items.sort(key=lambda r: r["id"])
    return rows


def prepare(directory, rows, mode):
    train = rows["train"] if mode == "mixed" else [r for r in rows["train"] if r["gold"]]
    if not train:
        raise ValueError("Empty training population")
    # Repeat the selected photos to match the mixed run's optimizer steps.
    # The fixed seed determines which images receive the extra presentation.
    ranked = sorted(train, key=lambda r: hashlib.sha256(f"42:{r['id']}".encode()).digest())
    n = len(rows["train"])
    presentations = (ranked * ((n + len(ranked) - 1) // len(ranked)))[:n] if mode == "gold" else train
    label_paths, counts = {}, Counter()
    for split, items in (("train", train), ("valid", rows["valid"])):
        target = directory / "labels" / split
        target.mkdir(parents=True)
        for row in items:
            annotations = row[mode] if split == "train" else row["mixed"]
            if split == "train":
                counts.update(a["target"] for a in annotations)
            path = target / (row["id"] + ".txt")
            path.write_text("\n".join(local_line(a) for a in annotations) + ("\n" if annotations else ""),
                            encoding="utf8")
            label_paths[Path(row["path"]).resolve()] = str(path)
    for split, items in (("train", presentations), ("valid", rows["valid"])):
        (directory / (split + ".txt")).write_text("\n".join(Path(r["path"]).as_posix() for r in items) + "\n",
                                                encoding="utf8")
    config = {"path": directory.as_posix(), "train": "train.txt", "val": "valid.txt", "names": list(LOCAL_CLASSES)}
    dataset = directory / "dataset.yaml"
    dataset.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf8")
    ids = "\n".join(r["id"] for r in presentations)
    info = {"unique_train_images": len(train), "train_families": len({r["group"] for r in train}),
            "presentations_per_epoch": len(presentations), "train_boxes": dict(counts),
            "presentation_sha256": hashlib.sha256(ids.encode()).hexdigest(),
            "validation_images": len(rows["valid"])}
    return dataset, label_paths, info


def local_metrics(metrics):
    box = metrics.box
    classes = {LOCAL_CLASSES[int(c)]: {"ap50": float(box.ap50[i]), "ap50_95": float(box.ap[i]),
               "precision": float(box.p[i]), "recall": float(box.r[i])}
               for i, c in enumerate(box.ap_class_index)}
    return {"map50": float(box.map50), "map50_95": float(box.map), "precision": float(box.mp),
            "recall": float(box.mr), "classes": classes}


def run(mode, checkpoint, output, epochs, device):
    if sha(checkpoint) != PRETRAINED_SHA:
        raise ValueError("Expected the pinned pretrained YOLO11s weights")
    if output.exists():
        raise FileExistsError(output)
    validate_export(OFFICIAL_ROOT, verify_images=False)
    rows = read_rows(OFFICIAL_ROOT)
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="dental_local_") as tmp:
        dataset, labels, info = prepare(Path(tmp), rows, mode)

        def label_paths(paths):
            return [labels[Path(p).resolve()] for p in paths]

        with patch.object(dataset_module, "img2label_paths", side_effect=label_paths):
            model = YOLO(str(checkpoint))
            model.train(data=str(dataset), epochs=epochs, batch=16, imgsz=640, device=device, seed=42,
                        patience=epochs, save_period=-1, project=str(output.parent.resolve()), name=output.name,
                        workers=0, optimizer="AdamW", lr0=.0005, lrf=.2, warmup_epochs=1, deterministic=True,
                        mosaic=0, mixup=0, copy_paste=0, close_mosaic=0, plots=False, hsv_h=0, hsv_s=0,
                        hsv_v=0, degrees=0, translate=.1, scale=.5, shear=0, perspective=0, flipud=0, fliplr=.5)
            best = Path(model.trainer.best)
            selected = YOLO(str(best))
            metrics = selected.val(data=str(dataset), split="val", device=device, imgsz=640, batch=16,
                                   workers=0, augment=False, plots=False, project=str(output.resolve()),
                                   name="validation", exist_ok=True, verbose=False)
    report = {"mode": mode, "classes": list(LOCAL_CLASSES), "seed": 42, "epochs": epochs, "batch": 16,
              "manifest_sha256": sha(OFFICIAL_ROOT / "manifest.jsonl"), "initial_checkpoint_sha256": sha(checkpoint),
              "checkpoint_sha256": sha(best), "script_sha256": sha(Path(__file__)),
              "policy_sha256": sha(Path(__import__("aidl_ml.detection.label_harmonization", fromlist=["__file__"]).__file__)),
              "population": info, "validation": local_metrics(metrics), "seconds": round(time.monotonic() - started, 2),
              "notes": "All 1,059 frozen validation photos and their original local-class boxes. "
                       "Gold is a source-selected candidate subset without clinical verification. "
                       "Mixed includes photos without local labels as background. No test evaluation."}
    (output / "localization_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps({"mode": mode, "map50_95": report["validation"]["map50_95"], "seconds": report["seconds"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("gold", "mixed"), required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("ml/checkpoints/yolo11/yolo11s.pt"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Epochs must be positive")
    run(args.mode, args.checkpoint, args.output, args.epochs, args.device)


if __name__ == "__main__":
    main()
