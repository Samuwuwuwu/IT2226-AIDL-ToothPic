"""Conservative source-scope masking for Ultralytics 8.4.245."""

import json
from pathlib import Path

import torch
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import RANK
from ultralytics.utils.loss import v8DetectionLoss

from aidl_ml.detection import CLASSES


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
            ident: sorted(set(row["coverage_assumed"]) & {a["target"] for a in row["source_annotations"]})
            for ident, row in provenance.items() if row["split"] in {"train", "valid"}}
        if weights:
            model.load(weights)
        return model
