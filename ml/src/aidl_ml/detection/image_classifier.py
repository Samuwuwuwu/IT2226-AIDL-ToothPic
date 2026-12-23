"""Train a seven-label image classifier on the frozen dental split.

Unrecorded findings are weak negative proxies. Combined calculus/stain labels
are masked for calculus unless a separate source supports that target.
"""

import argparse
import hashlib
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from PIL import Image, ImageEnhance, ImageOps
from torchvision import models
from torchvision.transforms import functional as TF

from aidl_ml.detection import CLASSES
from aidl_ml.detection.data import sha
from aidl_ml.detection.dataset_export import OFFICIAL_ROOT, validate_export
from aidl_ml.detection.label_harmonization import image_supervision

WEIGHTS_SHA = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
UNLABELLED_WEIGHT = 0.25


def average_precision(pairs):
    """Average precision with tied scores grouped at the same threshold."""
    positives = sum(label for _, label in pairs)
    if not positives:
        return None
    pairs = sorted(pairs, reverse=True)
    seen = hits = index = 0
    ap = 0.0
    while index < len(pairs):
        score = pairs[index][0]
        end = index
        group_hits = 0
        while end < len(pairs) and pairs[end][0] == score:
            group_hits += pairs[end][1]
            end += 1
        seen += end - index
        hits += group_hits
        ap += group_hits / positives * hits / seen
        index = end
    return ap


def score_predictions(records, scores, harmonized=True):
    """Score observed labels, explicitly excluding ambiguous pairs when requested."""
    if len(records) != len(scores):
        raise ValueError("Prediction population differs from references")
    classes = {}
    totals = {threshold: Counter() for threshold in (0.25, 0.5)}
    for i, cls in enumerate(CLASSES):
        pairs = [(float(score[i]), int(cls in row["positive" if harmonized else "raw"]))
                 for row, score in zip(records, scores)
                 if not harmonized or cls not in row["ambiguous"]]
        metrics = {"positive_images": sum(y for _, y in pairs), "scored_images": len(pairs),
                   "ap": average_precision(pairs), "thresholds": {}}
        for threshold, total in totals.items():
            counts = Counter((int(s >= threshold), y) for s, y in pairs)
            tp, fp, fn = counts[1, 1], counts[1, 0], counts[0, 1]
            total.update(tp=tp, fp=fp, fn=fn)
            metrics["thresholds"][str(threshold)] = rates(tp, fp, fn)
        classes[cls] = metrics
    aps = [c["ap"] for c in classes.values() if c["ap"] is not None]
    return {"macro_ap": sum(aps) / len(aps) if aps else None, "classes": classes,
            "micro": {str(t): rates(c["tp"], c["fp"], c["fn"]) for t, c in totals.items()}}


def rates(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


def load_records(root, splits=("train", "valid")):
    """Read image paths and source-supported targets from the frozen manifest."""
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf8"))
    rows = {split: [] for split in splits}
    with (root / "manifest.jsonl").open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            split = row.get("split")
            if row.get("status") != "accepted" or split not in rows:
                continue
            ident, annotations = row["image_id"], row["annotations"]
            positive, ambiguous = image_supervision(annotations)
            rows[split].append({"id": ident, "path": provenance[ident]["image_path"],
                "group": row["split_group_id"], "positive": positive, "ambiguous": ambiguous,
                "raw": {a["target"] for a in annotations}, "sources": provenance[ident]["sources"]})
    for items in rows.values():
        items.sort(key=lambda row: row["id"])
    groups = [{r["group"] for r in rows[split]} for split in splits]
    if any(a & b for i, a in enumerate(groups) for b in groups[i + 1:]):
        raise ValueError("Photo family crosses requested splits")
    return rows


def image_tensor(path, size, augment):
    with Image.open(path) as image:
        image.draft("RGB", (size, size))
        image = image.convert("RGB")
    if augment == "combined" and random.random() < .5:
        if random.random() < .5:
            image = image.rotate(random.choice((-10, 10)), resample=Image.Resampling.BILINEAR)
        else:
            image = ImageEnhance.Brightness(image).enhance(random.choice((.85, 1.15)))
            image = ImageEnhance.Contrast(image).enhance(random.choice((.9, 1.1)))
            image = ImageEnhance.Color(image).enhance(random.choice((.9, 1.1)))
    image = ImageOps.pad(image, (size, size), method=Image.Resampling.BILINEAR, color=(124, 116, 104))
    if augment and random.random() < 0.5:
        image = ImageOps.mirror(image)
    return TF.normalize(TF.to_tensor(image), MEAN, STD)


class ImageDataset(torch.utils.data.Dataset):
    def __init__(self, rows, size, augment=False, healthy_class=False):
        self.rows, self.size, self.augment, self.healthy_class = rows, size, augment, healthy_class

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        target = torch.tensor([float(c in row["positive"]) for c in CLASSES])
        weight = torch.tensor([0.0 if c in row["ambiguous"] else 1.0 if c in row["positive"] or c in row.get("negative", ())
                               else UNLABELLED_WEIGHT for c in CLASSES])
        if self.healthy_class:
            value = row.get("healthy_target")
            target = torch.cat((target, torch.tensor([float(value or 0)])))
            weight = torch.cat((weight, torch.tensor([float(value is not None)])))
        return image_tensor(row["path"], self.size, self.augment), target, weight


def seed_worker(_):
    random.seed(torch.initial_seed() % (2 ** 32))
    torch.set_num_threads(1)


def predict(model, loader, device):
    model.eval()
    scores = []
    with torch.inference_mode():
        for images, _, _ in loader:
            with torch.amp.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(images.to(device))
            scores.extend(logits.float().sigmoid().cpu().tolist())
    return scores


def run(weights, output, epochs=12, batch=64, workers=4, device_name="cuda", detector=None,
        records_override=None, training_view=None, seed=42, augmentation=True, healthy_class=False):
    if sha(weights) != WEIGHTS_SHA:
        raise ValueError("Expected the pinned torchvision ResNet18 weights")
    validate_export(OFFICIAL_ROOT, verify_images=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = torch.device(device_name)
    if records_override is not None and not training_view:
        raise ValueError("A research training view needs provenance")
    records = records_override if records_override is not None else load_records(OFFICIAL_ROOT)
    train, valid = records["train"], records["valid"]
    if {r["group"] for r in train} & {r["group"] for r in valid}:
        raise ValueError("Photo family crosses training and validation")
    generator = torch.Generator().manual_seed(seed)
    common = {"batch_size": batch, "num_workers": workers, "pin_memory": device.type == "cuda",
              "worker_init_fn": seed_worker, "persistent_workers": workers > 0}
    train_loader = torch.utils.data.DataLoader(ImageDataset(train, 224, augmentation, healthy_class), shuffle=True,
                                                generator=generator, **common)
    valid_loader = torch.utils.data.DataLoader(ImageDataset(valid, 224), shuffle=False, **common)
    positives = torch.tensor([sum(c in r["positive"] for r in train) for c in CLASSES], dtype=torch.float32)
    if (positives == 0).any():
        raise ValueError("Every class needs training positives")
    pos_weight = ((len(train) - positives) / positives).sqrt().to(device)
    if healthy_class:
        known = [r["healthy_target"] for r in train if r.get("healthy_target") is not None]
        positive = sum(known)
        if not 0 < positive < len(known):
            raise ValueError("Healthy class needs known positive and negative examples")
        pos_weight = torch.cat((pos_weight, torch.tensor([((len(known)-positive)/positive)**.5], device=device)))
    model = models.resnet18(weights=None)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.fc = torch.nn.Linear(model.fc.in_features, len(CLASSES) + int(healthy_class))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history, best_ap = [], -1.0
    started = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = torch.zeros((), device=device)
        for images, target, weight in train_loader:
            images, target, weight = images.to(device), target.to(device), weight.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(images)
                losses = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, target, pos_weight=pos_weight, reduction="none")
                loss = (losses * weight).sum() / weight.sum().clamp_min(1)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.detach()
        scheduler.step()
        scores = predict(model, valid_loader, device)
        metrics = score_predictions(valid, scores)
        ap = metrics["macro_ap"]
        history.append({"epoch": epoch, "loss": float(loss_sum) / len(train_loader), "macro_ap": ap})
        print(json.dumps(history[-1]), flush=True)
        if ap is not None and ap > best_ap:
            best_ap = ap
            torch.save(model.state_dict(), output / "best.pt")
            (output / "best_predictions.json").write_text(json.dumps(scores), encoding="utf8")
            best_epoch = epoch
    scores = json.loads((output / "best_predictions.json").read_text(encoding="utf8"))
    report = {"manifest_sha256": sha(OFFICIAL_ROOT / "manifest.jsonl"), "weights_sha256": WEIGHTS_SHA,
              "checkpoint_sha256": sha(output / "best.pt"), "script_sha256": sha(Path(__file__)),
              "validation_ids_sha256": hashlib.sha256("\n".join(r["id"] for r in valid).encode()).hexdigest(),
              "seed": seed, "healthy_class": healthy_class, "epochs": epochs, "best_epoch": best_epoch, "batch": batch, "workers": workers,
              "device": device_name, "train_images": len(train), "validation_images": len(valid),
              "unlabelled_weight": UNLABELLED_WEIGHT, "positive_weights": pos_weight.cpu().tolist(),
              "history": history, "harmonized": score_predictions(valid, scores),
              "raw_proxy": score_predictions(valid, scores, harmonized=False),
              "seconds": round(time.monotonic() - started, 2)}
    if training_view:
        report["training_view"] = {**training_view, "train_ids_sha256": hashlib.sha256(
            "\n".join(r["id"] for r in train).encode()).hexdigest()}
    if detector:
        from ultralytics import YOLO

        from aidl_ml.detection.checkpoint_provenance import verify_checkpoint
        from aidl_ml.detection.image_metrics import image_records

        verify_checkpoint(detector)
        model = YOLO(str(detector))
        detector_scores = {}
        yolo_device = "0" if device_name == "cuda" else device_name
        for row in image_records(model, OFFICIAL_ROOT / "dataset.yaml", "val", .001, yolo_device, 640, 16):
            detector_scores[row["image_id"]] = [row["max_scores"].get(c, 0.0) for c in CLASSES]
        if set(detector_scores) != {r["id"] for r in valid}:
            raise ValueError("Detector validation population differs")
        ordered = [detector_scores[r["id"]] for r in valid]
        report["detector"] = {"checkpoint_sha256": sha(detector), "confidence_floor": .001,
            "harmonized": score_predictions(valid, ordered), "raw_proxy": score_predictions(valid, ordered, False)}
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps({"best_epoch": best_epoch, "macro_ap": best_ap, "seconds": report["seconds"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--detector", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1 or args.workers < 0:
        parser.error("Epochs and batch must be positive, workers nonnegative")
    run(args.weights, args.output, args.epochs, args.batch, args.workers, args.device, args.detector)


if __name__ == "__main__":
    main()
