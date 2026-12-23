"""Train a matched pilot with object-centered crops on training photos only."""

import argparse
import hashlib
import json
import random
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from copy import deepcopy
from functools import partial
from math import sqrt
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from aidl_ml.detection import CLASSES
from aidl_ml.detection.checkpoint_provenance import verify_checkpoint
from aidl_ml.detection.data import sha
from aidl_ml.detection.dataset_export import OFFICIAL_ROOT, validate_export
from aidl_ml.detection.evaluate import summarize
from aidl_ml.detection.image_metrics import evaluate_images
from aidl_ml.detection.label_view import use_label_view
from ultralytics import YOLO
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.torch_utils import unwrap_model

FRACTION = 0.6
PROBABILITY = 0.65
MIN_VISIBLE = 0.5
POPULATION_SHA = "14f25b3aec1c0756f5b30ac710d0685dbc46ce0a63235735d510687ef79f2e1e"
PRETRAINED_SHA = {"85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5",
                  "d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95"}


def focus_crop(label, rng=random, probability=PROBABILITY):
    """Crop around a sampled target and retain boxes with sufficient visibility."""
    instances = label["instances"]
    if not len(instances) or rng.random() >= probability:
        return label
    height, width = label["img"].shape[:2]
    original = deepcopy(instances)
    instances.denormalize(width, height)
    instances.convert_bbox("xyxy")
    target = instances.bboxes[rng.randrange(len(instances))]
    cx, cy = (target[0] + target[2]) / 2, (target[1] + target[3]) / 2
    cw, ch = max(1, round(width * FRACTION)), max(1, round(height * FRACTION))
    x = min(max(round(cx - rng.uniform(.25, .75) * cw), 0), width - cw)
    y = min(max(round(cy - rng.uniform(.25, .75) * ch), 0), height - ch)
    areas = instances.bbox_areas.copy()
    keep = instances.crop((x, y, x + cw, y + ch))
    keep &= instances.bbox_areas >= MIN_VISIBLE * areas
    if not keep.any():
        label["instances"] = original
        return label
    instances = instances[keep]
    instances.normalize(cw, ch)
    label["instances"] = instances
    label["cls"] = label["cls"][keep]
    label["img"] = label["img"][y:y + ch, x:x + cw]
    label["resized_shape"] = (ch, cw)
    return label


class FocusDataset(YOLODataset):
    def build_transforms(self, hyp):
        transforms = super().build_transforms(hyp)
        if self.augment:
            transforms.insert(0, focus_crop)
        return transforms


class FocusTrainer(DetectionTrainer):
    def build_dataset(self, img_path, mode="train", batch=None):
        if mode != "train":
            return super().build_dataset(img_path, mode, batch)
        stride = max(int(unwrap_model(self.model).stride.max()), 32)
        return FocusDataset(img_path=img_path, imgsz=self.args.imgsz, batch_size=batch, augment=True,
                            hyp=self.args, rect=False, cache=False, single_cls=False, stride=stride, pad=0.0,
                            prefix="train: ", task="detect", classes=None, data=self.data, fraction=1.0)


def source_weights(population):
    """Temper source imbalance within each class using training photos only."""
    sources = {}
    with (OFFICIAL_ROOT / "manifest.jsonl").open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            if row.get("status") != "accepted" or row.get("split") != "train" or row["image_id"] not in population:
                continue
            counts = defaultdict(Counter)
            for annotation in row["annotations"]:
                counts[annotation["target"]][annotation["source"]] += 1
            sources[row["image_id"]] = {
                cls: min(values, key=lambda s: (-values[s], s)) for cls, values in counts.items()}
    if set(sources) != set(population) or any(not v for v in sources.values()):
        raise ValueError("Source sampling population differs from the pilot")
    counts = Counter((cls, source) for row in sources.values() for cls, source in row.items())
    largest = {cls: max(n for (c, _), n in counts.items() if c == cls) for cls in CLASSES}
    raw = {key: min(4.0, sqrt(largest[key[0]] / n)) for key, n in counts.items()}
    means = {cls: sum(n * raw[cls, s] for (c, s), n in counts.items() if c == cls)
             / sum(n for (c, _), n in counts.items() if c == cls) for cls in CLASSES}
    return {ident: sum(raw[cls, s] / means[cls] for cls, s in row.items()) / len(row)
            for ident, row in sources.items()}


class SourceTrainer(DetectionTrainer):
    def __init__(self, *args, weights, **kwargs):
        self.source_weights = weights
        super().__init__(*args, **kwargs)

    def get_dataloader(self, dataset_path, batch_size=16, rank=-1, mode="train"):
        if mode != "train":
            return super().get_dataloader(dataset_path, batch_size, rank, mode)
        from ultralytics.data.build import InfiniteDataLoader
        from ultralytics.utils import RANK

        if RANK != -1 or self.args.workers != 0:
            raise ValueError("Source pilot requires one process and workers=0")
        dataset = self.build_dataset(dataset_path, mode, batch_size)
        weights = [self.source_weights[Path(p).stem] for p in dataset.im_files]
        sampler = torch.utils.data.WeightedRandomSampler(weights, len(weights), replacement=True,
            generator=torch.Generator().manual_seed(self.args.seed))
        return InfiniteDataLoader(dataset, batch_size=min(batch_size, len(dataset)), sampler=sampler,
                                  num_workers=0, pin_memory=self.device.type == "cuda",
                                  collate_fn=dataset.collate_fn)


def load_population(path):
    """Rebuild the matched pilot population when the saved local list is absent."""
    if path.is_file():
        return json.loads(path.read_text(encoding="utf8"))
    groups = defaultdict(list)
    with (OFFICIAL_ROOT / "manifest.jsonl").open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            if row.get("status") != "accepted" or row.get("split") != "train":
                continue
            annotations = row["annotations"]
            masked = [i for i, a in enumerate(annotations)
                      if a.get("target") == "calculus" and a.get("mapping") == "combined_label_as_calculus"
                      and not any(e.get("target") == "calculus" and e.get("mapping") == "source_mapping"
                                  and e.get("source") not in (None, "school", "school_pseudo")
                                  and e.get("kind") != "pseudo"
                                  for e in [*a.get("merged_from", []), *a.get("related_evidence", [])])]
            if len(masked) != len(annotations):
                groups[row["split_group_id"]].append((row["image_id"], row["primary_source"],
                    {a["target"] for a in annotations}, masked))
    strata = defaultdict(list)
    for group, rows in groups.items():
        key = (tuple(sorted({r[1] for r in rows})), tuple(sorted({c for r in rows for c in r[2]})))
        strata[key].append(group)
    selected = {}
    for members in strata.values():
        ordered = sorted(members, key=lambda g: hashlib.sha256(f"42:{g}".encode()).digest())
        for group in ordered[:max(1, round(len(ordered) * .5))]:
            selected.update({ident: masked for ident, _, _, masked in groups[group]})
    return selected


def prepare_view(directory, population):
    fingerprint = hashlib.sha256(json.dumps(population, sort_keys=True).encode()).hexdigest()
    if fingerprint != POPULATION_SHA:
        raise ValueError("Pilot population differs from the matched baseline")
    provenance = json.loads((OFFICIAL_ROOT / "provenance.json").read_text(encoding="utf8"))
    ids = {"train": sorted(population), "valid": sorted(i for i, r in provenance.items() if r["split"] == "valid")}
    if any(provenance[i]["split"] != split for split, items in ids.items() for i in items):
        raise ValueError("Pilot includes an image from another split")
    labels = {}
    for split, items in ids.items():
        target = directory / "labels" / split
        target.mkdir(parents=True)
        paths = []
        for ident in items:
            image = Path(provenance[ident]["image_path"])
            paths.append(image.as_posix())
            label = target / (ident + ".txt")
            shutil.copyfile(OFFICIAL_ROOT / "labels" / split / label.name, label)
            labels[image.resolve()] = str(label)
        (directory / (split + ".txt")).write_text("\n".join(paths) + "\n", encoding="utf8")
    config = {"path": directory.as_posix(), "train": "train.txt", "val": "valid.txt", "names": list(CLASSES)}
    dataset = directory / "dataset.yaml"
    dataset.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf8")
    return dataset, labels


def run(checkpoint, population, output, device, mode="focus"):
    import ultralytics.data.dataset as dataset_module

    validate_export(OFFICIAL_ROOT)
    if mode == "capacity":
        if sha(checkpoint) not in PRETRAINED_SHA:
            raise ValueError("Capacity pilot requires the pinned YOLO11s or YOLO11m pretrained weights")
    else:
        verify_checkpoint(checkpoint)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    population = load_population(population)
    weights = source_weights(population) if mode == "source" else None
    trainer = partial(SourceTrainer, weights=weights) if weights else FocusTrainer if mode == "focus" else None
    batch = 8 if mode == "capacity" else 16
    with tempfile.TemporaryDirectory(prefix="dental_focus_") as temporary:
        dataset, labels = prepare_view(Path(temporary), population)

        def label_paths(paths):
            return [labels[Path(p).resolve()] for p in paths]

        model = YOLO(str(checkpoint))
        with patch.object(dataset_module, "img2label_paths", side_effect=label_paths):
            model.train(trainer=trainer, data=str(dataset), epochs=8, batch=batch, imgsz=640,
                        device=device, seed=42, patience=8, save_period=-1, project=str(output.parent.resolve()),
                        name=output.name, workers=0, optimizer="AdamW", lr0=.0005, lrf=.2, warmup_epochs=1,
                        deterministic=True, mosaic=0, mixup=0, copy_paste=0, close_mosaic=0, plots=False,
                        hsv_h=0, hsv_s=0, hsv_v=0, degrees=0, translate=.1, scale=.5, shear=0,
                        perspective=0, flipud=0, fliplr=.5)
    best = Path(model.trainer.best)
    selected = YOLO(str(best))
    canonical = OFFICIAL_ROOT / "dataset.yaml"
    with use_label_view(canonical):
        metrics = selected.val(data=str(canonical), split="val", device=device, imgsz=640, batch=16,
                               workers=0, augment=False, plots=False, project=str(output.resolve()),
                               name="validation", exist_ok=True, verbose=False)
    image = evaluate_images(selected, best, canonical, "val", output / "image_validation", .25, device, 640, 16)
    report = {"split": "val", "initial_checkpoint_sha256": sha(checkpoint), "checkpoint_sha256": sha(best),
              "manifest_sha256": sha(OFFICIAL_ROOT / "manifest.jsonl"), "population_sha256": POPULATION_SHA,
              "script_sha256": sha(Path(__file__)), "mode": mode,
              "crop_fraction_per_axis": FRACTION if mode == "focus" else None,
              "crop_probability": PROBABILITY if mode == "focus" else 0,
              "min_visible": MIN_VISIBLE if mode == "focus" else None, "seed": 42, "epochs": 8, "batch": batch,
              "sampling_weights_sha256": (hashlib.sha256(json.dumps(weights, sort_keys=True).encode()).hexdigest()
                                           if weights else None),
              "box": summarize(metrics), "image_level": image["overall"],
              "image_proxy": image["closed_world_proxy"], "seconds": round(time.monotonic() - started, 2)}
    (output / (mode + "_metrics.json")).write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps({"map50_95": report["box"]["map50_95"],
                      "image_recall": report["image_level"]["micro"]["recall"]}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("ml/checkpoints/toothpic_detector/best.pt"))
    parser.add_argument("--population", type=Path,
                        default=Path("ml/runs/detection/quality_pilot_standard_s42/pilot_population.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--mode", choices=("focus", "source", "capacity"), default="focus")
    args = parser.parse_args()
    run(args.checkpoint, args.population, args.output, args.device, args.mode)


if __name__ == "__main__":
    main()
