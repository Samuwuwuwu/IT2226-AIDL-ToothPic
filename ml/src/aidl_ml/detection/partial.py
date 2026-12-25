"""Conservative source-scope masking for Ultralytics 8.4.245."""

import json
from collections import Counter
from copy import copy
from pathlib import Path

import torch
import yaml
import cv2
import numpy as np
from torch.utils.data import WeightedRandomSampler
from ultralytics.data.build import InfiniteDataLoader
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import RANK
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.torch_utils import EarlyStopping

from aidl_ml.detection import CLASSES
from aidl_ml.detection.dataset_export import V2_POLICY


IMAGE_PRESENCE_CONFIDENCE = 0.25


class MaskedBCE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.coverage = None

    def forward(self, scores, targets):
        if self.coverage is None:
            raise RuntimeError("Missing source coverage")
        loss = torch.nn.functional.binary_cross_entropy_with_logits(scores, targets, reduction="none")
        # Positive assignments always contribute. Unknown class negatives do not.
        mask = torch.maximum(self.coverage[:, None, :].to(loss), (targets > 0).to(loss))
        return loss * mask


class ScopeLoss(v8DetectionLoss):
    def __init__(self, model):
        super().__init__(model)
        self.bce = MaskedBCE()
        self.scopes = model.source_scopes
        self.class_names = model.class_names

    def __call__(self, preds, batch):
        masks = []
        for file in batch["im_file"]:
            ident = Path(file).stem
            if ident not in self.scopes:
                raise ValueError(f"Missing coverage for {ident}")
            masks.append([float(c in self.scopes[ident]) for c in self.class_names])
        self.bce.coverage = torch.tensor(masks, device=self.device)
        return super().__call__(preds, batch)


class ScopeModel(DetectionModel):
    def init_criterion(self):
        return ScopeLoss(self)


class MinimumEpochEarlyStopping(EarlyStopping):
    """Keep Ultralytics patience, but start counting only after a minimum epoch."""

    def __init__(self, patience, minimum_epochs):
        super().__init__(patience=patience)
        self.minimum_epochs = int(minimum_epochs)
        self.started_at_minimum = False

    def __call__(self, epoch, fitness):
        if fitness is None or epoch < self.minimum_epochs:
            self.possible_stop = False
            return False
        if not self.started_at_minimum:
            self.best_epoch = epoch
            self.best_fitness = fitness
            self.started_at_minimum = True
            self.possible_stop = False
            return False
        return super().__call__(epoch, fitness)


class PhotometricView:
    """Deterministic image-only preprocessing; boxes and family IDs are untouched."""
    def __init__(self, mode):
        self.mode = mode

    def __call__(self, labels):
        if self.mode == "none":
            return labels
        image = labels["img"]
        # Ultralytics applies this before tensor formatting, in HWC BGR uint8.
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            raise TypeError("Expected an HWC BGR image before YOLO formatting")
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        light, a, b = cv2.split(lab)
        if self.mode == "clahe":
            light = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(light)
        elif self.mode == "illumination_normalization":
            field = cv2.GaussianBlur(light, (0, 0), sigmaX=31.0, sigmaY=31.0)
            corrected = light.astype(np.float32) * (128.0 / np.maximum(field.astype(np.float32), 16.0))
            light = np.clip(corrected, 0, 255).astype(np.uint8)
        else:
            raise ValueError(f"Unknown photometric view: {self.mode}")
        labels["img"] = cv2.cvtColor(cv2.merge((light, a, b)), cv2.COLOR_LAB2BGR)
        return labels


class ScopeTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = self.set_model_names_for_load(
            ScopeModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1))
        data = yaml.safe_load(Path(self.args.data).read_text(encoding="utf8"))
        model.class_names = list(data["names"])
        model.negative_policy = data.get("toothpic_negative_policy", "positive_classes_only")
        model.preprocess = data.get("toothpic_preprocess", "none")
        model.preprocess_scope = data.get("toothpic_preprocess_scope", "train_val")
        self.toothpic_minimum_epochs = int(data.get("toothpic_minimum_epochs", 0))
        if self.toothpic_minimum_epochs < 0:
            raise ValueError("toothpic_minimum_epochs cannot be negative")
        if model.preprocess_scope not in {"train", "train_val"}:
            raise ValueError(f"Unknown preprocessing scope: {model.preprocess_scope}")
        model.family_sampling = data.get("toothpic_family_sampling", False)
        provenance = json.loads((Path(data["path"]) / "provenance.json").read_text(encoding="utf8"))
        model.source_scopes = {}
        for ident, row in provenance.items():
            if row["split"] not in {"train", "valid"}:
                continue
            label = Path(data["path"]) / "labels" / row["split"] / f"{ident}.txt"
            positives = set()
            for line in label.read_text(encoding="utf8").splitlines():
                if line.strip():
                    class_id = int(float(line.split()[0]))
                    if class_id < len(model.class_names):
                        positives.add(model.class_names[class_id])
            if model.negative_policy == "cross_class_closed_world" and not row.get("normal_control"):
                scope = set(model.class_names)
            else:
                scope = positives
            if row.get("normal_control"):
                scope = set(model.class_names)
            model.source_scopes[ident] = sorted(scope)
        if weights:
            model.load(weights)
        return model

    def _setup_train(self):
        super()._setup_train()
        minimum_epochs = self.toothpic_minimum_epochs
        if minimum_epochs:
            if minimum_epochs > self.args.epochs:
                raise ValueError("toothpic_minimum_epochs cannot exceed epochs")
            self.stopper = MinimumEpochEarlyStopping(self.args.patience, minimum_epochs)

    def build_dataset(self, img_path, mode="train", batch=None):
        dataset = super().build_dataset(img_path, mode, batch)
        preprocess = getattr(self.model, "preprocess", "none")
        scope = getattr(self.model, "preprocess_scope", "train_val")
        apply_preprocess = scope == "train_val" or (scope == "train" and mode == "train")
        if preprocess != "none" and apply_preprocess:
            transforms = getattr(dataset, "transforms", None)
            if transforms is None or not hasattr(transforms, "transforms"):
                raise RuntimeError("YOLO dataset transform pipeline changed; refusing silent preprocessing skip")
            transforms.transforms.insert(0, PhotometricView(preprocess))
        return dataset

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        if mode != "train" or not getattr(self.model, "family_sampling", False):
            return super().get_dataloader(dataset_path, batch_size, rank, mode)
        if rank != -1:
            raise RuntimeError("Family sampling currently requires a single-process device")
        dataset = self.build_dataset(dataset_path, mode, batch_size)
        data = yaml.safe_load(Path(self.args.data).read_text(encoding="utf8"))
        provenance = json.loads((Path(data["path"]) / "provenance.json").read_text(encoding="utf8"))
        classes = list(data["names"])
        counts = Counter()
        image_rows = []
        for file in dataset.im_files:
            row = provenance[Path(file).stem]
            label = Path(data["path"]) / "labels" / row["split"] / f"{Path(file).stem}.txt"
            positives = set()
            for line in label.read_text(encoding="utf8").splitlines():
                if line.strip():
                    class_id = int(float(line.split()[0]))
                    if class_id < len(classes):
                        positives.add(classes[class_id])
            image_rows.append((row.get("photo_family_id") or row.get("split_group_id") or Path(file).stem,
                               positives))
        family_classes = {}
        family_sizes = Counter(family for family, _ in image_rows)
        for family, positives in image_rows:
            family_classes.setdefault(family, set()).update(positives)
        for positives in family_classes.values():
            counts.update(positives)
        maximum = max(counts.values(), default=1)
        family_weights = {}
        for family, positives in family_classes.items():
            ratios = [np.sqrt(maximum / max(counts[name], 1)) for name in positives]
            family_weights[family] = min(3.0, float(np.mean(ratios))) if ratios else 1.0
        weights = torch.as_tensor([family_weights[family] / family_sizes[family]
                                   for family, _ in image_rows], dtype=torch.double)
        sampler = WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True,
                                        generator=torch.Generator().manual_seed(int(self.args.seed)))
        return InfiniteDataLoader(dataset=dataset, batch_size=min(batch_size, len(dataset)),
                                  sampler=sampler, shuffle=False, num_workers=0,
                                  collate_fn=dataset.collate_fn, pin_memory=torch.cuda.is_available(),
                                  drop_last=False)

    def get_validator(self):
        data = yaml.safe_load(Path(self.args.data).read_text(encoding="utf8"))
        export = json.loads((Path(data["path"]) / "export.json").read_text(encoding="utf8"))
        validator = (ImagePresenceValidator if export.get("policy") == V2_POLICY else DetectionValidator)
        return validator(self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks)


class ImagePresenceValidator(DetectionValidator):
    """Add image-presence F1 to V2's existing detector validation each epoch."""

    def __init__(self, dataloader=None, save_dir=None, args=None, _callbacks=None):
        super().__init__(dataloader, save_dir, args, _callbacks)
        data = yaml.safe_load(Path(self.args.data).read_text(encoding="utf8"))
        self.class_names = list(data["names"])
        self.negative_policy = data.get("toothpic_negative_policy", "positive_classes_only")
        self.root = Path(data["path"]).resolve()
        self.provenance = json.loads((self.root / "provenance.json").read_text(encoding="utf8"))

    def __call__(self, trainer=None, model=None, **kwargs):
        if trainer is not None:
            self.current_epoch = trainer.epoch + 1
        return super().__call__(trainer=trainer, model=model, **kwargs)

    def init_metrics(self, model):
        super().init_metrics(model)
        self.image_presence_counts = {cls: Counter() for cls in CLASSES}

    def update_metrics(self, preds, batch):
        for image_path, pred in zip(batch["im_file"], preds):
            row = self.provenance[Path(image_path).stem]
            scores = {}
            for class_index, confidence in zip(pred["cls"].tolist(), pred["conf"].tolist()):
                cls = self.class_names[int(class_index)]
                scores[cls] = max(scores.get(cls, 0.0), float(confidence))
            label = self.root / "labels" / row["split"] / f"{Path(image_path).stem}.txt"
            positives = set()
            if label.is_file():
                for line in label.read_text(encoding="utf8").splitlines():
                    if line.strip():
                        class_id = int(float(line.split()[0]))
                        if class_id < len(self.class_names):
                            positives.add(self.class_names[class_id])
            is_normal = bool(row.get("normal_control"))
            for cls in self.class_names:
                predicted = scores.get(cls, 0.0) >= IMAGE_PRESENCE_CONFIDENCE
                counts = self.image_presence_counts[cls]
                if cls in positives:
                    counts["tp" if predicted else "fn"] += 1
                elif is_normal or self.negative_policy == "cross_class_closed_world":
                    counts["fp" if predicted else "tn"] += 1
        super().update_metrics(preds, batch)

    def get_stats(self):
        stats = super().get_stats()
        classes, class_f1 = {}, []
        for cls, counts in self.image_presence_counts.items():
            positives = counts["tp"] + counts["fn"]
            if not positives:
                continue
            predicted_positive = counts["tp"] + counts["fp"]
            precision = counts["tp"] / predicted_positive if predicted_positive else 0.0
            recall = counts["tp"] / positives
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            classes[cls] = {**{key: counts[key] for key in ("tp", "fp", "fn", "tn")},
                            "precision": precision, "recall": recall, "f1": f1}
            class_f1.append(f1)
        if self.training:
            report = {"epoch": self.current_epoch, "confidence": IMAGE_PRESENCE_CONFIDENCE,
                      "macro_f1": sum(class_f1) / len(class_f1) if class_f1 else 0.0,
                      "macro_classes": len(class_f1), "classes": classes}
            with (Path(self.save_dir) / "image_presence_metrics.jsonl").open("a", encoding="utf8") as stream:
                stream.write(json.dumps(report, sort_keys=True) + "\n")
        return stats
