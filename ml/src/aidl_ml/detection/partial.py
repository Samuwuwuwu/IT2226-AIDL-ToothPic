"""Conservative source-scope masking for Ultralytics 8.4.245."""

import json
import random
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
from ultralytics.utils.loss import BboxLoss
from ultralytics.utils.tal import bbox2dist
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


class MaskedQualityClassificationLoss(torch.nn.Module):
    """QFL/VFL elementwise losses with the same per-image unknown-label mask as BCE."""

    def __init__(self, mode: str, gamma: float = 2.0, alpha: float = 0.75, beta: float = 2.0):
        super().__init__()
        if mode not in {"quality_focal", "varifocal"}:
            raise ValueError(f"Unsupported quality classification loss: {mode}")
        self.mode = mode
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.coverage = None

    def forward(self, scores: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.coverage is None:
            raise RuntimeError("Missing source coverage")
        probability = scores.sigmoid()
        bce = torch.nn.functional.binary_cross_entropy_with_logits(scores, targets, reduction="none")
        positive = targets > 0
        if self.mode == "quality_focal":
            loss = bce * (targets - probability).abs().pow(self.beta)
        else:
            weight = self.alpha * probability.pow(self.gamma) * (~positive).to(scores.dtype)
            weight = weight + targets * positive.to(targets.dtype)
            loss = bce * weight
        mask = torch.maximum(self.coverage[:, None, :].to(loss), positive.to(loss))
        return loss * mask


class WiseIoUv3(torch.nn.Module):
    """Author-code WIoU v3: distance attention plus non-monotonic outlier gain."""

    def __init__(self, alpha: float = 1.7, delta: float = 2.7, momentum: float = 0.01):
        super().__init__()
        if alpha <= 1 or delta <= 0 or not 0 < momentum <= 1:
            raise ValueError("Invalid Wise-IoU v3 alpha, delta or momentum")
        self.alpha = float(alpha)
        self.delta = float(delta)
        self.momentum = float(momentum)
        # This buffer is part of the detector state_dict so checkpoint/resume retains the EMA.
        self.register_buffer("iou_mean", torch.tensor(1.0))

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        intersection_lt = torch.maximum(prediction[..., :2], target[..., :2])
        intersection_rb = torch.minimum(prediction[..., 2:4], target[..., 2:4])
        intersection_wh = (intersection_rb - intersection_lt).clamp_min(0)
        intersection = intersection_wh[..., 0] * intersection_wh[..., 1]
        pred_wh = (prediction[..., 2:4] - prediction[..., :2]).clamp_min(0)
        target_wh = (target[..., 2:4] - target[..., :2]).clamp_min(0)
        union = pred_wh[..., 0] * pred_wh[..., 1] + target_wh[..., 0] * target_wh[..., 1] - intersection
        iou_loss = 1.0 - intersection / union.clamp_min(1e-9)
        if self.training:
            with torch.no_grad():
                self.iou_mean.mul_(1.0 - self.momentum).add_(self.momentum * iou_loss.detach().mean())

        pred_center = (prediction[..., :2] + prediction[..., 2:4]) * 0.5
        target_center = (target[..., :2] + target[..., 2:4]) * 0.5
        center_distance = (pred_center - target_center).square().sum(-1)
        outer_lt = torch.minimum(prediction[..., :2], target[..., :2])
        outer_rb = torch.maximum(prediction[..., 2:4], target[..., 2:4])
        outer_wh = (outer_rb - outer_lt).clamp_min(1e-9)
        diagonal = outer_wh.square().sum(-1).detach().clamp_min(1e-9)
        distance_attention = torch.exp((center_distance / diagonal).clamp(max=20.0))
        beta = iou_loss.detach() / self.iou_mean.detach().clamp_min(1e-9)
        dynamic_gain = beta / (self.delta * torch.pow(self.alpha, beta - self.delta))
        return distance_attention * dynamic_gain * iou_loss


class WiseIoUBboxLoss(BboxLoss):
    """Keeps Ultralytics DFL intact while replacing only its overlap loss."""

    def __init__(self, reg_max: int, wiou: WiseIoUv3):
        super().__init__(reg_max)
        self.wiou = wiou

    def _iou_and_dist(self, pred, target, anchors):
        return 1.0 - self.wiou(pred, target), bbox2dist(anchors, target)


class FeatureStyleMix:
    """Pickle-safe forward hook for training-only MixStyle feature statistics."""

    def __init__(self, probability: float, alpha: float):
        if not 0.0 <= probability <= 1.0 or alpha <= 0:
            raise ValueError("Invalid MixStyle probability or beta alpha")
        self.probability = float(probability)
        self.alpha = float(alpha)

    def __call__(self, module, inputs, output):
        if not module.training or not isinstance(output, torch.Tensor) or output.ndim != 4:
            return output
        batch = int(output.shape[0])
        if batch < 2 or random.random() >= self.probability:
            return output
        mean = output.mean(dim=(2, 3), keepdim=True).detach()
        std = (output.var(dim=(2, 3), keepdim=True, unbiased=False) + 1e-6).sqrt().detach()
        normalized = (output - mean) / std
        lam = torch.distributions.Beta(self.alpha, self.alpha).sample((batch, 1, 1, 1)).to(output.device)
        permutation = torch.randperm(batch, device=output.device)
        mixed_mean = lam * mean + (1.0 - lam) * mean[permutation]
        mixed_std = lam * std + (1.0 - lam) * std[permutation]
        return normalized * mixed_std + mixed_mean


class SoftDistributionDFL(torch.nn.Module):
    """Gaussian-softened target distribution for the four DFL box-edge distances."""

    def __init__(self, reg_max: int, sigma_bins: float):
        super().__init__()
        if reg_max < 2 or sigma_bins <= 0:
            raise ValueError("Soft DFL requires reg_max >= 2 and positive sigma")
        self.reg_max = int(reg_max)
        self.sigma_bins = float(sigma_bins)

    def forward(self, pred_dist: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target = target.clamp(0, self.reg_max - 1 - 0.01)
        bins = torch.arange(self.reg_max, device=target.device, dtype=target.dtype)
        weights = torch.exp(-0.5 * ((bins - target.unsqueeze(-1)) / self.sigma_bins).square())
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(torch.finfo(weights.dtype).tiny)
        logp = torch.nn.functional.log_softmax(pred_dist.view(*target.shape, self.reg_max), dim=-1)
        return -(weights * logp).sum(-1).mean(-1, keepdim=True)


class ScopeLoss(v8DetectionLoss):
    def __init__(self, model):
        super().__init__(model)
        classification_mode = getattr(model, "classification_loss", "bce")
        if classification_mode == "quality_focal":
            self.bce = MaskedQualityClassificationLoss(
                "quality_focal", beta=float(getattr(model, "quality_focal_beta", 2.0)))
        elif classification_mode == "varifocal":
            self.bce = MaskedQualityClassificationLoss(
                "varifocal", gamma=float(getattr(model, "varifocal_gamma", 2.0)),
                alpha=float(getattr(model, "varifocal_alpha", 0.75)))
        elif classification_mode == "bce":
            self.bce = MaskedBCE()
        else:
            raise ValueError(f"Unknown classification loss: {classification_mode}")
        if getattr(model, "box_regression_loss", "ciou") == "wiou_v3":
            self.bbox_loss = WiseIoUBboxLoss(self.reg_max, model.toothpic_wiou_v3).to(self.device)
        elif getattr(model, "box_regression_loss", "ciou") != "ciou":
            raise ValueError(f"Unknown box regression loss: {model.box_regression_loss}")
        soft_sigma = float(getattr(model, "soft_dfl_sigma", 0.0))
        if soft_sigma > 0:
            self.bbox_loss.dfl_loss = SoftDistributionDFL(self.reg_max, soft_sigma).to(self.device)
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
    def __init__(self, mode, apply_probability: float = 1.0,
                 clahe_clip_limit: float = 2.0, clahe_tile_grid=(8, 8)):
        if not 0.0 <= apply_probability <= 1.0:
            raise ValueError("Photometric apply probability must be in [0, 1]")
        if clahe_clip_limit <= 0 or len(clahe_tile_grid) != 2 or min(clahe_tile_grid) < 1:
            raise ValueError("Invalid CLAHE clip limit or tile grid")
        self.mode = mode
        self.apply_probability = float(apply_probability)
        self.clahe_clip_limit = float(clahe_clip_limit)
        self.clahe_tile_grid = tuple(int(value) for value in clahe_tile_grid)

    def __call__(self, labels):
        if self.mode == "none":
            return labels
        if np.random.random() >= self.apply_probability:
            return labels
        image = labels["img"]
        # Ultralytics applies this before tensor formatting, in HWC BGR uint8.
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            raise TypeError("Expected an HWC BGR image before YOLO formatting")
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        light, a, b = cv2.split(lab)
        if self.mode == "clahe":
            light = cv2.createCLAHE(clipLimit=self.clahe_clip_limit,
                                    tileGridSize=self.clahe_tile_grid).apply(light)
        elif self.mode == "illumination_normalization":
            field = cv2.GaussianBlur(light, (0, 0), sigmaX=31.0, sigmaY=31.0)
            corrected = light.astype(np.float32) * (128.0 / np.maximum(field.astype(np.float32), 16.0))
            light = np.clip(corrected, 0, 255).astype(np.uint8)
        else:
            raise ValueError(f"Unknown photometric view: {self.mode}")
        labels["img"] = cv2.cvtColor(cv2.merge((light, a, b)), cv2.COLOR_LAB2BGR)
        return labels


class BoxTargetJitter:
    """Perturb training boxes after image geometry, immediately before YOLO formatting."""

    def __init__(self, mode: str, center_fraction: float, size_min: float, size_max: float):
        if mode not in {"center", "size", "center_size"}:
            raise ValueError(f"Unknown box target jitter mode: {mode}")
        if not 0.0 <= center_fraction <= 0.5 or not 0.0 < size_min <= size_max:
            raise ValueError("Invalid box target jitter range")
        self.mode = mode
        self.center_fraction = center_fraction
        self.size_min = size_min
        self.size_max = size_max

    def __call__(self, labels):
        instances = labels.get("instances")
        if instances is None or len(instances) == 0:
            return labels
        original_format = instances._bboxes.format
        normalized = bool(instances.normalized)
        height, width = labels["img"].shape[:2]
        bound_w, bound_h = (1.0, 1.0) if normalized else (float(width), float(height))
        instances.convert_bbox("xywh")
        boxes = instances.bboxes
        centers_x, centers_y = boxes[:, 0].copy(), boxes[:, 1].copy()
        widths, heights = boxes[:, 2].copy(), boxes[:, 3].copy()
        if self.mode in {"center", "center_size"}:
            centers_x += np.random.uniform(-self.center_fraction, self.center_fraction, len(boxes)) * widths
            centers_y += np.random.uniform(-self.center_fraction, self.center_fraction, len(boxes)) * heights
        if self.mode in {"size", "center_size"}:
            widths *= np.random.uniform(self.size_min, self.size_max, len(boxes))
            heights *= np.random.uniform(self.size_min, self.size_max, len(boxes))
        centers_x = np.clip(centers_x, 0.0, bound_w)
        centers_y = np.clip(centers_y, 0.0, bound_h)
        half_w, half_h = widths / 2.0, heights / 2.0
        x1, x2 = np.maximum(0.0, centers_x - half_w), np.minimum(bound_w, centers_x + half_w)
        y1, y2 = np.maximum(0.0, centers_y - half_h), np.minimum(bound_h, centers_y + half_h)
        valid = (x2 > x1) & (y2 > y1)
        boxes[:, 0] = (x1 + x2) / 2.0
        boxes[:, 1] = (y1 + y2) / 2.0
        boxes[:, 2] = x2 - x1
        boxes[:, 3] = y2 - y1
        boxes[~valid, 2:] = np.maximum(boxes[~valid, 2:], 1e-6)
        instances.convert_bbox(original_format)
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
        model.clahe_clip_limit = float(data.get("toothpic_clahe_clip_limit", 2.0))
        model.clahe_tile_grid = tuple(int(value) for value in data.get("toothpic_clahe_tile_grid", [8, 8]))
        model.classification_loss = data.get("toothpic_classification_loss", "bce")
        model.quality_focal_beta = float(data.get("toothpic_quality_focal_beta", 2.0))
        model.varifocal_gamma = float(data.get("toothpic_varifocal_gamma", 2.0))
        model.varifocal_alpha = float(data.get("toothpic_varifocal_alpha", 0.75))
        model.box_regression_loss = data.get("toothpic_box_regression_loss", "ciou")
        if model.box_regression_loss == "wiou_v3":
            model.toothpic_wiou_v3 = WiseIoUv3(
                alpha=float(data.get("toothpic_wiou_alpha", 1.7)),
                delta=float(data.get("toothpic_wiou_delta", 2.7)),
                momentum=float(data.get("toothpic_wiou_momentum", 0.01)),
            )
        model.stochastic_clahe_probability = float(data.get("toothpic_stochastic_clahe_probability", 0.0))
        model.mixstyle_probability = float(data.get("toothpic_mixstyle_probability", 0.0))
        model.mixstyle_alpha = float(data.get("toothpic_mixstyle_alpha", 0.1))
        model.mixstyle_stages = [int(index) for index in data.get("toothpic_mixstyle_stages", [])]
        self.toothpic_minimum_epochs = int(data.get("toothpic_minimum_epochs", 0))
        if self.toothpic_minimum_epochs < 0:
            raise ValueError("toothpic_minimum_epochs cannot be negative")
        if model.preprocess_scope not in {"train", "train_val"}:
            raise ValueError(f"Unknown preprocessing scope: {model.preprocess_scope}")
        model.family_sampling = data.get("toothpic_family_sampling", False)
        model.soft_dfl_sigma = float(data.get("toothpic_soft_dfl_sigma", 0.0))
        model.target_jitter = data.get("toothpic_target_jitter", "none")
        model.center_jitter_fraction = float(data.get("toothpic_center_jitter_fraction", 0.10))
        model.size_jitter_min = float(data.get("toothpic_size_jitter_min", 0.90))
        model.size_jitter_max = float(data.get("toothpic_size_jitter_max", 1.10))
        model.mao_refinement = bool(data.get("toothpic_mao_refinement", False))
        model.mao_warmup_epochs = int(data.get("toothpic_mao_warmup_epochs", 5))
        model.mao_iou_threshold = float(data.get("toothpic_mao_iou_threshold", 0.50))
        model.mao_update_fraction = float(data.get("toothpic_mao_update_fraction", 0.50))
        if model.mao_warmup_epochs < 1 or not 0.0 <= model.mao_iou_threshold <= 1.0:
            raise ValueError("Invalid Mao refinement warmup or IoU threshold")
        if not 0.0 < model.mao_update_fraction <= 1.0:
            raise ValueError("Mao update fraction must be in (0, 1]")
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
        if model.mixstyle_probability > 0:
            if not model.mixstyle_stages:
                raise ValueError("MixStyle is enabled without backbone stages")
            graph = model.model
            for index in model.mixstyle_stages:
                if not 0 <= index < len(graph) or type(graph[index]).__name__ != "C3k2":
                    raise ValueError(f"MixStyle stage {index} is not a supported YOLO11 C3k2 stage")
                hook_exists = any(isinstance(hook, FeatureStyleMix)
                                  for hook in graph[index]._forward_hooks.values())
                if not hook_exists:
                    graph[index].register_forward_hook(
                        FeatureStyleMix(model.mixstyle_probability, model.mixstyle_alpha))
        return model

    def _setup_train(self):
        super()._setup_train()
        minimum_epochs = self.toothpic_minimum_epochs
        if minimum_epochs:
            if minimum_epochs > self.args.epochs:
                raise ValueError("toothpic_minimum_epochs cannot exceed epochs")
            self.stopper = MinimumEpochEarlyStopping(self.args.patience, minimum_epochs)
        if getattr(self.model, "mao_refinement", False):
            if self.world_size > 1:
                raise RuntimeError("Mao refinement is currently single-process only")
            self.callbacks["on_fit_epoch_end"].append(self._refine_training_boxes)

    def build_dataset(self, img_path, mode="train", batch=None):
        dataset = super().build_dataset(img_path, mode, batch)
        preprocess = getattr(self.model, "preprocess", "none")
        scope = getattr(self.model, "preprocess_scope", "train_val")
        apply_preprocess = scope == "train_val" or (scope == "train" and mode == "train")
        if preprocess != "none" and apply_preprocess:
            transforms = getattr(dataset, "transforms", None)
            if transforms is None or not hasattr(transforms, "transforms"):
                raise RuntimeError("YOLO dataset transform pipeline changed; refusing silent preprocessing skip")
            transforms.transforms.insert(0, PhotometricView(
                preprocess, clahe_clip_limit=float(self.model.clahe_clip_limit),
                clahe_tile_grid=self.model.clahe_tile_grid))
        stochastic_probability = float(getattr(self.model, "stochastic_clahe_probability", 0.0))
        if mode == "train" and stochastic_probability > 0:
            transforms = getattr(dataset, "transforms", None)
            if transforms is None or not hasattr(transforms, "transforms"):
                raise RuntimeError("YOLO train transform pipeline changed; refusing a silent stochastic CLAHE skip")
            transforms.transforms.insert(0, PhotometricView(
                "clahe", stochastic_probability,
                clahe_clip_limit=float(self.model.clahe_clip_limit),
                clahe_tile_grid=self.model.clahe_tile_grid))
        target_jitter = getattr(self.model, "target_jitter", "none")
        if mode == "train" and target_jitter != "none":
            transforms = getattr(dataset, "transforms", None)
            if transforms is None or not hasattr(transforms, "transforms") or not transforms.transforms:
                raise RuntimeError("YOLO target transforms are unavailable; refusing a silent jitter skip")
            transforms.transforms.insert(-1, BoxTargetJitter(
                target_jitter,
                float(self.model.center_jitter_fraction),
                float(self.model.size_jitter_min),
                float(self.model.size_jitter_max),
            ))
        return dataset

    @staticmethod
    def _box_iou_xyxy(left, right):
        x1 = torch.maximum(left[:, None, 0], right[None, :, 0])
        y1 = torch.maximum(left[:, None, 1], right[None, :, 1])
        x2 = torch.minimum(left[:, None, 2], right[None, :, 2])
        y2 = torch.minimum(left[:, None, 3], right[None, :, 3])
        intersection = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
        left_area = (left[:, 2] - left[:, 0]).clamp(min=0) * (left[:, 3] - left[:, 1]).clamp(min=0)
        right_area = (right[:, 2] - right[:, 0]).clamp(min=0) * (right[:, 3] - right[:, 1]).clamp(min=0)
        return intersection / (left_area[:, None] + right_area[None, :] - intersection).clamp(min=1e-9)

    @torch.no_grad()
    def _refine_training_boxes(self, trainer):
        """Mao-style online update: same-class prediction, IoU > threshold, half-step to it."""
        completed_epoch = int(self.epoch) + 1
        if completed_epoch < self.model.mao_warmup_epochs or completed_epoch >= int(self.epochs):
            return
        dataset = self.train_loader.dataset
        image_files = list(dataset.im_files)
        if not image_files:
            return
        from ultralytics import YOLO

        current_model = self.ema.ema if getattr(self, "ema", None) is not None else self.model
        predictor = YOLO(str(self.args.model))
        predictor.model = current_model
        predictions = predictor.predict(
            source=image_files,
            stream=True,
            imgsz=int(self.args.imgsz),
            batch=max(1, min(int(self.args.batch), 16)),
            device=str(self.device),
            conf=0.001,
            iou=0.7,
            max_det=300,
            verbose=False,
            save=False,
        )
        file_index = {str(Path(path).resolve()): index for index, path in enumerate(image_files)}
        prediction_by_index = {}
        for result in predictions:
            index = file_index.get(str(Path(result.path).resolve()))
            if index is None or result.boxes is None or len(result.boxes) == 0:
                continue
            height, width = result.orig_shape
            boxes = result.boxes.xyxy.detach().to("cpu", dtype=torch.float32)
            boxes[:, (0, 2)] /= max(width, 1)
            boxes[:, (1, 3)] /= max(height, 1)
            classes = result.boxes.cls.detach().to("cpu", dtype=torch.int64)
            prediction_by_index[index] = (boxes.clamp(0.0, 1.0), classes)
        changed_by_class = Counter()
        changed = 0
        fraction = float(self.model.mao_update_fraction)
        threshold = float(self.model.mao_iou_threshold)
        for image_index, (predicted_boxes, predicted_classes) in prediction_by_index.items():
            label = dataset.labels[image_index]
            classes = np.asarray(label.get("cls", []), dtype=np.int64).reshape(-1)
            bboxes = np.asarray(label.get("bboxes", []), dtype=np.float32).reshape(-1, 4)
            if not len(bboxes):
                continue
            old = torch.from_numpy(bboxes.copy())
            centers = old[:, :2]
            half = old[:, 2:] / 2
            gt_xyxy = torch.cat((centers - half, centers + half), dim=1).clamp(0.0, 1.0)
            for target_index, class_id in enumerate(classes):
                candidates = predicted_boxes[predicted_classes == int(class_id)]
                if not len(candidates):
                    continue
                overlaps = self._box_iou_xyxy(gt_xyxy[target_index:target_index + 1], candidates)[0]
                match = int(overlaps.argmax())
                if float(overlaps[match]) <= threshold:
                    continue
                refined = gt_xyxy[target_index] * (1.0 - fraction) + candidates[match] * fraction
                refined[:2] = torch.minimum(refined[:2], refined[2:])
                center = (refined[:2] + refined[2:]) / 2
                size = (refined[2:] - refined[:2]).clamp(min=1e-6)
                bboxes[target_index] = torch.cat((center, size)).numpy()
                changed += 1
                if int(class_id) < len(self.model.class_names):
                    changed_by_class[self.model.class_names[int(class_id)]] += 1
            label["bboxes"] = bboxes
        log_path = Path(self.save_dir) / "mao_refinement.jsonl"
        with log_path.open("a", encoding="utf8") as stream:
            stream.write(json.dumps({
                "epoch_completed": completed_epoch,
                "images_with_predictions": len(prediction_by_index),
                "boxes_updated": changed,
                "boxes_updated_by_class": dict(changed_by_class),
                "iou_threshold": threshold,
                "update_fraction": fraction,
            }) + "\n")
        print(f"Mao box refinement after epoch {completed_epoch}: updated {changed} training boxes", flush=True)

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
