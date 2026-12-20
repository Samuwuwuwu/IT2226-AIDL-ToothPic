"""Compare whole-image and overlapping-crop DINO proposals with the same NMS."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

from aidl_ml.annotation.evaluation import summarize
from aidl_ml.annotation.filtering import filter_predictions
from aidl_ml.annotation.grounding_dino import GroundingDinoTeacher
from aidl_ml.annotation.prompts import Labels, read_yaml
from aidl_ml.annotation.schemas import save_annotations
from aidl_ml.annotation.tiling import corner_tiles, offset_finding, suppress_overlaps
from aidl_ml.datasets.manifest import ImageStore, sample_records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", default="school_oral")
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tile-fraction", type=float, default=0.7)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    args = parser.parse_args()
    if not 0.5 <= args.tile_fraction <= 1 or not 0 < args.nms_iou <= 1 or args.limit < 1:
        parser.error("Invalid tile fraction, NMS IoU or limit")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Output must be new or empty")
    if args.input.is_dir() and (args.output.resolve() == args.input.resolve()
                                or args.input.resolve() in args.output.resolve().parents):
        parser.error("Output must be outside the input directory")
    os.environ["HF_HUB_OFFLINE"] = "1"
    labels = Labels.load(ROOT / "ml/configs/labels.yaml")
    config = read_yaml(ROOT / "ml/configs/annotation/grounding_dino.yaml")
    config.update(local_files_only=True, cache_dir=str(ROOT / "ml/artifacts/huggingface/hub"))
    with ImageStore(args.input) as store:
        selected = {"caries", "calculus", "tooth_discoloration", "mouth_ulcer", "normal"}
        records = [r for r in store.manifest(args.source) if r.original_label in selected]
        records = sample_records(records, args.limit, args.seed, stratified=True)
        if not records:
            parser.error("No matching images")
        teacher = GroundingDinoTeacher(config)
        query = labels.queries("open", None, "combined")[0]
        for mode in ("full-nms", "tiles-nms"):
            teacher.synchronize()
            teacher.reset_peak_memory()
            start = time.perf_counter()
            output = []
            filtered = Counter()
            for record in records:
                findings = []
                with store.image(record.relative_path) as image:
                    tiles = ([(0, 0, record.width, record.height)] if mode == "full-nms" else
                             corner_tiles(record.width, record.height, args.tile_fraction))
                    for x1, y1, x2, y2 in tiles:
                        with image.crop((x1, y1, x2, y2)) as crop:
                            predictions = teacher.predict([crop], query)[0]
                            found, counts = filter_predictions(predictions, labels, crop.width, crop.height)
                            filtered.update(counts)
                            findings.extend(offset_finding(f, x1, y1) for f in found)
                metadata = teacher.metadata("open", [query])
                metadata.configuration = {**metadata.configuration, "study_mode": mode,
                                          "tile_fraction": args.tile_fraction, "nms_iou": args.nms_iou}
                output.append(replace(record, teacher=metadata,
                                      findings=suppress_overlaps(findings, args.nms_iou)))
            teacher.synchronize()
            elapsed = time.perf_counter() - start
            summary = summarize(output)
            summary.update(mode="open", prompt_style="combined", study_mode=mode,
                           seed=args.seed, stratified=True, elapsed_seconds=elapsed,
                           gpu_memory=teacher.memory_observation(), filtered_predictions=dict(filtered))
            destination = args.output / mode
            destination.mkdir(parents=True, exist_ok=True)
            save_annotations(destination / "annotations.json", output)
            (destination / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            print(f"Saved {mode} to {destination} in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
