"""Run independent local Qwen media and ToothVLM teacher streams on the school ZIP."""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import os
import socket
import sys
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

from aidl_ml.annotation.teacher_review import build_review
from aidl_ml.annotation.pseudo_labels import augment_predictions, uncertain_indices, validate_policy
from aidl_ml.annotation.teacher_run import (
    build_manifest, digest_file, prepare_run, read_json, read_stream, run_lock, run_stage,
)
from aidl_ml.datasets.manifest import ImageStore

CHECKPOINT = ROOT / "ml/artifacts/teacher_checkpoints/toothvlm_dinov3.pth"
DEFAULT_OUTPUT = ROOT / "data/annotations/school_teacher_full_v1"
DEFAULT_POLICY = ROOT / "ml/configs/annotation/school_pseudo_policy.json"


def package_versions(names):
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def source_digest(directory):
    import hashlib
    h = hashlib.sha256()
    files = sorted(p for p in directory.rglob("*.py") if ".git" not in p.parts and "__pycache__" not in p.parts)
    if not files:
        raise ValueError(f"Missing local model source: {directory}")
    for path in files:
        h.update(path.relative_to(directory).as_posix().encode() + b"\0")
        h.update(bytes.fromhex(digest_file(path)))
    return h.hexdigest()


def qwen_transient(exc):
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code == 429 or 500 <= exc.code < 600
    return isinstance(exc, (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError))


def run_tooth(args, manifest, store):
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "ml/artifacts/ultra_config"))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    import run_dental_teachers_hibogi as tooth

    config = {"model": "ToothVLM", "checkpoint_sha256": digest_file(CHECKPOINT),
              "toothvlm_source_sha256": source_digest(ROOT / "ml/artifacts/toothvlm_source/new_dinoyolo_src"),
              "dinov3_source_sha256": source_digest(ROOT / "ml/artifacts/dinov3_source/dinov3"),
              "adapter_sha256": digest_file(ROOT / "scripts/run_dental_teachers_hibogi.py"),
              "pipeline_sha256": digest_file(Path(__file__)),
              "size": 1024, "raw_score_floor": 0.10, "device": args.device,
              "seed": 42,
              "classes": list(tooth.NAMES), "prompt": None, "input": "full image letterboxed",
              "packages": package_versions(("torch", "torchvision", "ultralytics", "Pillow"))}
    predictor = None

    def predict(image):
        nonlocal predictor
        if predictor is None:
            import torch
            torch.manual_seed(42)
            predictor = tooth.toothvlm_predictor(1024, args.device)
        return [p for p in predictor(image) if p["score"] >= 0.10]

    try:
        run_stage(args.output, "toothvlm", manifest, store, config, predict,
                  lambda exc: False, retries=0, resume=args.resume)
    finally:
        predictor = None
        gc.collect()
        if "torch" in sys.modules:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def run_qwen(args, manifest, store):
    import screen_school_oral_regions as qwen

    model = qwen.model_metadata(args.model)
    config = {"model": model, "prompt": qwen.MEDIA_PROMPT, "schema": qwen.MEDIA_SCHEMA,
              "options": {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 180},
              "max_image_side": 896, "jpeg_quality": 92, "endpoint": qwen.BASE,
              "adapter_sha256": digest_file(ROOT / "scripts/screen_school_oral_regions.py"),
              "pipeline_sha256": digest_file(Path(__file__))}
    run_stage(args.output, "qwen", manifest, store, config,
              lambda image: qwen.classify(image, args.model, qwen.MEDIA_PROMPT, qwen.MEDIA_SCHEMA),
              qwen_transient, retries=3, resume=args.resume)
    if qwen.model_metadata(args.model) != model:
        raise ValueError("Ollama model changed during the run. Start a new run with a stable model.")


def run_consistency(args, manifest, store, policy):
    raw = read_stream(args.output, "toothvlm", manifest)
    if len(raw) != len(manifest):
        raise ValueError("Complete ToothVLM before running consistency")
    # Revalidate the original detector configuration against the current checkpoint and runtime.
    if not args.resume:
        raise ValueError("Consistency requires the existing run with --resume")
    run_tooth(args, manifest, store)
    import run_dental_teachers_hibogi as tooth

    config = {"detector_config_sha256": digest_file(args.output / "toothvlm.config.json"),
              "policy": policy, "implementation_sha256": digest_file(ROOT / "ml/src/aidl_ml/annotation/pseudo_labels.py"),
              "transforms": ["horizontal_flip", "brightness_then_contrast"], "seed": 42}
    by_id = {r["image_id"]: r["result"] for r in raw}
    predictor = None

    def predict(image, record):
        nonlocal predictor
        boxes = by_id[record["image_id"]]
        indices = uncertain_indices(boxes, image.width, image.height, policy)
        if not indices:
            return {"performed": False, "flip": [], "lighting": []}
        if predictor is None:
            import torch
            torch.manual_seed(42)
            predictor = tooth.toothvlm_predictor(1024, args.device)
        return augment_predictions(image, lambda im: [p for p in predictor(im) if p["score"] >= 0.10], policy)

    try:
        run_stage(args.output, "consistency", manifest, store, config, predict, lambda exc: False,
                  retries=0, resume=True, with_record=True)
    finally:
        predictor = None
        gc.collect()
        if "torch" in sys.modules:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/dataset.zip")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--stage", choices=("all", "toothvlm", "qwen", "consistency", "report"), default="all")
    parser.add_argument("--device", default="0", help="ToothVLM device, e.g. 0 or cpu")
    parser.add_argument("--model", default="qwen3-vl:8b-instruct")
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="First image per source label only")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if not args.output.is_relative_to((ROOT / "data").resolve()):
        parser.error("Output must be under the gitignored data directory")
    if args.stage in ("report", "consistency") and not args.resume:
        parser.error("Report and consistency require --resume")
    try:
        with run_lock(args.output), ImageStore(args.input) as store:
            policy = validate_policy(read_json(args.policy))
            manifest = build_manifest(store, "school_oral", args.smoke)
            identity = {"schema_version": 1, "input_sha256": digest_file(args.input),
                        "source": "school_oral", "scope": "smoke" if args.smoke else "full",
                        "pseudo_policy": policy,
                        "pipeline_sha256": digest_file(Path(__file__)),
                        "run_engine_sha256": digest_file(ROOT / "ml/src/aidl_ml/annotation/teacher_run.py"),
                        "review_sha256": digest_file(ROOT / "ml/src/aidl_ml/annotation/teacher_review.py"),
                        "pseudo_code_sha256": digest_file(ROOT / "ml/src/aidl_ml/annotation/pseudo_labels.py")}
            prepare_run(args.output, manifest, identity, args.resume)
            if args.stage in ("all", "toothvlm"):
                run_tooth(args, manifest, store)
            if args.stage in ("all", "consistency"):
                if args.stage == "all":
                    args.resume = True
                run_consistency(args, manifest, store, policy)
            if args.stage in ("all", "qwen"):
                run_qwen(args, manifest, store)
            if args.stage in ("all", "report"):
                build_review(args.output, manifest, store)
                print(f"Review: {args.output / 'final/index.html'}", flush=True)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
