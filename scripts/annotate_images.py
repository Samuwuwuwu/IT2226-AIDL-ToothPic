"""Run local teacher annotation on a file, folder or ZIP."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml" / "src"))

from aidl_ml.annotation.pipeline import annotate
from aidl_ml.annotation.preview import export_gallery
from aidl_ml.annotation.prompts import Labels, read_yaml
from aidl_ml.annotation.schemas import save_annotations
from aidl_ml.dataset_screen import resolve_canonical_label
from aidl_ml.datasets.coco import export_coco
from aidl_ml.datasets.manifest import (
    SPLITS,
    ImageStore,
    sample_records,
    screen_duplicates,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", choices=["grounding-dino", "florence2"], required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New or empty output directory")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--labels", type=Path, default=ROOT / "ml/configs/labels.yaml")
    parser.add_argument("--source", default="school_oral", help="Stable dataset source identifier")
    parser.add_argument("--label", help="Explicit image-level label for unlabelled paths")
    parser.add_argument("--source-split", choices=sorted(SPLITS), help="Known source split")
    parser.add_argument("--split", choices=sorted(set(SPLITS.values())), help="Filter existing splits")
    parser.add_argument("--classes", nargs="+", help="Filter original image-level labels")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stratified", action="store_true")
    parser.add_argument("--screen-duplicates", action="store_true",
                        help="Report SHA-256 and dHash neighbours across the input before sampling")
    parser.add_argument("--dhash-threshold", type=int, default=6)
    parser.add_argument("--mode", choices=["class-guided", "open", "both"], default="class-guided")
    parser.add_argument("--prompt-style", choices=["combined", "per-class"], default="combined")
    parser.add_argument("--device")
    parser.add_argument("--precision", choices=["auto", "float32", "float16", "bfloat16"])
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--box-threshold", type=float)
    parser.add_argument("--text-threshold", type=float)
    parser.add_argument("--florence-task", choices=[
        "<OPEN_VOCABULARY_DETECTION>", "<CAPTION_TO_PHRASE_GROUNDING>", "<OD>"
    ])
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--record-raw", action="store_true",
                        help="Save teacher phrases and boxes before canonical filtering for review")
    parser.add_argument("--preview-limit", type=int, default=12)
    args = parser.parse_args()
    try:
        if args.teacher != "grounding-dino" and (
            args.box_threshold is not None or args.text_threshold is not None
        ):
            raise ValueError("Box and text thresholds apply to Grounding DINO only")
        if args.florence_task and args.teacher != "florence2":
            raise ValueError("--florence-task requires --teacher florence2")
        if args.output.exists() and any(args.output.iterdir()):
            raise ValueError(f"Output directory must be empty: {args.output}")
        if args.input.is_dir() and (
            args.output.resolve() == args.input.resolve()
            or args.input.resolve() in args.output.resolve().parents
        ):
            raise ValueError("Output must be outside the input directory")
        if args.preview and args.preview_limit < 1:
            raise ValueError("Preview limit must be positive")
        config_name = "grounding_dino" if args.teacher == "grounding-dino" else "florence2"
        config = read_yaml(args.config or ROOT / f"ml/configs/annotation/{config_name}.yaml")
        if args.florence_task:
            config["task"] = args.florence_task
        for key in ("device", "precision", "batch_size", "box_threshold", "text_threshold"):
            if (value := getattr(args, key)) is not None:
                config[key] = value
        if args.offline:
            config["local_files_only"] = True
            # AutoProcessor also probes optional files. Disable Hub requests for all loaders.
            os.environ["HF_HUB_OFFLINE"] = "1"
        if args.teacher == "florence2":
            os.environ.setdefault("HF_MODULES_CACHE", str(ROOT / "ml/artifacts/huggingface/modules"))
        config.setdefault("cache_dir", str(ROOT / "ml/artifacts/huggingface/hub"))
        labels = Labels.load(args.labels)
        with ImageStore(args.input) as store:
            records = store.manifest(args.source, label=args.label, split=args.source_split)
            duplicates = (screen_duplicates(records, store, dhash_threshold=args.dhash_threshold)
                          if args.screen_duplicates else None)
            if args.split:
                records = [r for r in records if r.source_split == args.split]
            if args.classes:
                selected = {resolve_canonical_label(name) for name in args.classes}
                if None in selected:
                    raise ValueError("One or more --classes values are unknown")
                records = [r for r in records if r.original_label in selected]
            if not records:
                raise ValueError("No images match the selection")
            records = sample_records(records, args.limit, args.seed, stratified=args.stratified)
            start = time.perf_counter()
            if args.teacher == "grounding-dino":
                from aidl_ml.annotation.grounding_dino import GroundingDinoTeacher
                teacher = GroundingDinoTeacher(config)
            else:
                from aidl_ml.annotation.florence2 import Florence2Teacher
                teacher = Florence2Teacher(config)
            load_seconds = time.perf_counter() - start
            modes = ["class-guided", "open"] if args.mode == "both" else [args.mode]
            if duplicates is not None:
                args.output.mkdir(parents=True, exist_ok=True)
                (args.output / "duplicate_report.json").write_text(
                    json.dumps(duplicates, indent=2) + "\n", encoding="utf-8"
                )
            for mode in modes:
                raw = [] if args.record_raw else None
                def progress(done: int, total: int, current_mode: str = mode) -> None:
                    if done == total or done % 10 == 0:
                        print(f"{current_mode}: {done}/{total}", flush=True)
                annotated, summary = annotate(
                    records, store, teacher, labels, mode=mode, style=args.prompt_style,
                    progress=progress, raw_predictions=raw,
                )
                summary.update({"seed": args.seed, "stratified": args.stratified,
                                "model_load_seconds": load_seconds})
                output = args.output / mode if len(modes) > 1 else args.output
                output.mkdir(parents=True, exist_ok=True)
                save_annotations(output / "annotations.json", annotated)
                export_coco(output / "coco.json", annotated, labels)
                if raw is not None:
                    (output / "raw_predictions.json").write_text(
                        json.dumps(raw, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                    )
                (output / "summary.json").write_text(
                    json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )
                if args.preview:
                    export_gallery(output / "gallery", annotated, store, args.preview_limit)
                print(f"Saved {mode} results to {output}", flush=True)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
