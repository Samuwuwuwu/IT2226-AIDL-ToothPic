"""Build or verify the canonical dental dataset without running training or Qwen."""

import argparse
import hashlib
import os
import platform
import shutil
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from aidl_ml.detection.data import materialize_image, sha
from aidl_ml.detection.dataset_export import validate_export, write_export
from aidl_ml.detection.dataset_pipeline import build_records, summarize
from build_dental_pooled_splits import assign_pooled
from dental_dataset_inputs import Inputs
from dental_dataset_leakage import audit_and_regroup

DEFAULT = Path("data/detection/dental_canonical")
PREVIOUS_IMAGES = Path("data/detection/v3_source/images")


class ImageMaterializer:
    def __init__(self):
        self.existing = {p.stem: p for p in PREVIOUS_IMAGES.glob("*/*") if p.is_file()}

    def __call__(self, inputs, row, destination):
        # Reference identical historical rasters without copying or modifying them.
        previous = self.existing.get(row["image_id"])
        if previous and sha(previous) == row["sha256"]:
            return previous.resolve()
        ref = row["image_ref"]
        ident = row["decisions"][-1]["node"]
        inputs.raw(ident)  # Verify the source hash and open its store.
        materialize_image(inputs.stores[ref["path"]], ref, row["sha256"], destination)
        matches = list(destination.parent.glob(destination.name + ".*"))
        if len(matches) != 1:
            raise ValueError(f"Could not materialize {destination.name}")
        return matches[0]


def code_hashes():
    paths = [*(Path("scripts") / name for name in (
        "build_dental_dataset.py", "dental_dataset_inputs.py", "dental_dataset_leakage.py", "build_dental_pooled_splits.py",
        "build_dental_splits.py", "build_dental_registry.py", "audit_roboflow_candidates.py",
        "audit_dental_split_leakage.py", "audit_dental_pixel_quality.py", "audit_dental_dataset_health.py",
        "filter_dental_augmentations.py", "merge_dental_candidates.py")),
        *(Path("ml/src/aidl_ml/detection") / name for name in (
            "__init__.py", "data.py", "dataset_export.py", "dataset_families.py", "dataset_quality.py", "label_view.py",
            "dataset_pipeline.py", "family_merge.py", "quality.py", "quality_view.py"))]
    return {p.as_posix(): sha(p) for p in paths}


def build(output, seed):
    if output.exists():
        raise FileExistsError(f"{output} already exists. Verify it or choose a different output.")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        inputs = Inputs(stack)
        fingerprints = inputs.fingerprints()
        print("Building photo groups and merging source annotations", flush=True)
        records = build_records(inputs, assign_pooled, seed, progress=lambda s: print(s, flush=True))
        print("Checking proposed splits for additional geometric matches", flush=True)
        links = audit_and_regroup(records, inputs, assign_pooled, seed,
                                  progress=lambda s: print(s, flush=True))
        summary = summarize(records)
        print(f"Exporting {summary['counts'].get('accepted/train', 0)} training images", flush=True)
        metadata = {"seed": seed, "split_fractions": [0.8, 0.1, 0.1], "input_sha256": fingerprints,
                    "code_sha256": code_hashes(), "summary": summary, "additional_links": len(links),
                    "environment": {"python": platform.python_version(), "opencv": cv2.__version__,
                                    "numpy": np.__version__},
                    "quality_policy": "Existing conservative exposure/uniformity and guarded color rules; "
                    "recorded severe media excluded, remaining unreviewed images retained.",
                    "holdout_policy": "Source-native or source-declared unaugmented, without known padding or "
                    "declared stretching/contrast. Upstream history may be unknown.",
                    "qwen_enabled": False, "pseudo_labels_enabled": False}
        with tempfile.TemporaryDirectory(prefix=output.name + ".building-", dir=output.parent) as tmp:
            stage = Path(tmp) / "dataset"
            stage.mkdir()
            write_export(stage, output, records, ImageMaterializer(), inputs, links, metadata)
            validate_export(stage, destination=output)
            os.replace(stage, output)
    return validate_export(output, verify_images=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify", action="store_true", help="Verify an existing export and image hashes")
    args = parser.parse_args()
    result = validate_export(args.output) if args.verify else build(args.output, args.seed)
    print(result)


if __name__ == "__main__":
    main()
