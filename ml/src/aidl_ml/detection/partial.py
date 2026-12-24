"""Conservative source-scope masking for Ultralytics 8.4.245."""

import json
from collections import Counter
from copy import copy
from pathlib import Path

import torch
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import RANK
from ultralytics.utils.loss import v8DetectionLoss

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

    def __call__(self, preds, batch):
        masks = []
        for file in batch["im_file"]:
            ident = Path(file).stem
            if ident not in self.scopes:
                raise ValueError(f"Missing coverage for {ident}")
            masks.append([float(c in self.scopes[ident]) for c in CLASSES])
        self.bce.coverage = torch.tensor(masks, device=self.device)
        return super().__call__(preds, batch)


class ScopeModel(DetectionModel):
    def init_criterion(self):
        return ScopeLoss(self)


class ScopeTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = self.set_model_names_for_load(
            ScopeModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1))
        provenance = json.loads((Path(self.args.data).parent / "provenance.json").read_text(encoding="utf8"))
        # An image may contain other findings even when its source supports them.
        # Only supervise negative anchors for classes actually annotated in the image.
        model.source_scopes = {
            ident: (list(CLASSES) if row.get("image_labels", {}).get("normal") else
                    sorted(set(row["coverage_assumed"]) & {a["target"] for a in row["source_annotations"]}))
            for ident, row in provenance.items() if row["split"] in {"train", "valid"}}
        if weights:
            model.load(weights)
        return model

    def get_validator(self):
        export = json.loads((Path(self.args.data).resolve().parent / "export.json").read_text(encoding="utf8"))
        validator = (ImagePresenceValidator if export.get("policy") == V2_POLICY else DetectionValidator)
        return validator(self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks)


class ImagePresenceValidator(DetectionValidator):
    """Add image-presence F1 to V2's existing detector validation each epoch."""

    def __init__(self, dataloader=None, save_dir=None, args=None, _callbacks=None):
        super().__init__(dataloader, save_dir, args, _callbacks)
        root = Path(self.args.data).resolve().parent
        self.provenance = json.loads((root / "provenance.json").read_text(encoding="utf8"))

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
                cls = CLASSES[int(class_index)]
                scores[cls] = max(scores.get(cls, 0.0), float(confidence))
            positives = {annotation["target"] for annotation in row["source_annotations"]}
            is_normal = bool(row.get("normal_control"))
            for cls in CLASSES:
                predicted = scores.get(cls, 0.0) >= IMAGE_PRESENCE_CONFIDENCE
                counts = self.image_presence_counts[cls]
                if cls in positives:
                    counts["tp" if predicted else "fn"] += 1
                elif is_normal:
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
