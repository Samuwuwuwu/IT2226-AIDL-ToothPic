"""Build or verify the canonical dental dataset without running training or Qwen."""

import argparse
import json
import os
import platform
import shutil
import sys
import tempfile
import zipfile
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from aidl_ml.detection.data import materialize_image, sha
from aidl_ml.detection.dataset_export import (OFFICIAL_LOCK, OFFICIAL_ROOT, frozen_contract,
                                             OFFICIAL_V2_LOCK, OFFICIAL_V2_ROOT, V2_POLICY,
                                             validate_export, validate_frozen_contract, write_export)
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
        if ref.get("type") == "file":
            source = Path(ref["path"])
            target = destination.with_suffix(source.suffix.lower())
            shutil.copy2(source, target)
            if sha(target) != row["sha256"]:
                raise ValueError(f"Materialized source hash mismatch: {ident}")
            return target
        materialize_image(inputs.stores[ref["path"]], ref, row["sha256"], destination)
        matches = list(destination.parent.glob(destination.name + ".*"))
        if len(matches) != 1:
            raise ValueError(f"Could not materialize {destination.name}")
        return matches[0]


def validate_saved_photo_graph(records, inputs):
    """Validate split assignments against every saved exact/geometric family link."""
    node_split = {}
    for row in records:
        if row["status"] != "accepted":
            continue
        for member in row["members"]:
            node_split[member["node"]] = row["split_group_id"]

    exact, candidate, split_only = inputs.graph_edges()
    saved = [(a, b, "exact_or_family") for a, b in (*exact, *candidate, *split_only)]
    for pair in inputs.pairs():
        if (pair["correlation"] >= .70 and pair["inliers"] >= 18
                and pair["inlier_fraction"] >= .35
                and min(pair["overlap"]) >= .15 and max(pair["overlap"]) >= .60):
            saved.append((pair["query"], pair["reference"], "saved_geometric_link"))

    links = []
    for a, b, method in saved:
        if a not in node_split or b not in node_split:
            continue
        if node_split[a] != node_split[b]:
            raise ValueError(f"Known photo-family link crosses splits: {a} / {b}")
        links.append({"query": a, "reference": b, "method": method,
                      "split_group_id": node_split[a]})
    return links


def code_hashes():
    paths = [*(Path("scripts") / name for name in (
        "build_dental_dataset.py", "dental_dataset_inputs.py", "dental_dataset_leakage.py", "build_dental_pooled_splits.py",
        "build_dental_splits.py", "build_dental_registry.py", "audit_roboflow_candidates.py",
        "audit_dental_candidate_links.py",
        "audit_dental_split_leakage.py", "audit_dental_pixel_quality.py", "audit_dental_dataset_health.py",
        "filter_dental_augmentations.py", "merge_dental_candidates.py")),
        *(Path("ml/src/aidl_ml/detection") / name for name in (
            "__init__.py", "data.py", "dataset_export.py", "dataset_families.py", "dataset_quality.py", "label_view.py",
            "dataset_pipeline.py", "family_merge.py", "quality.py", "quality_view.py"))]
    return {p.as_posix(): sha(p) for p in paths}


def archive_official(output):
    """Keep the previous manifest, export and lock before replacing the official view."""
    old_lock = OFFICIAL_LOCK.read_bytes()
    lock = json.loads(old_lock)
    digest = lock["manifest_sha256"]
    if sha(output / "manifest.jsonl") != digest:
        raise ValueError("The existing official manifest does not match its lock")
    history = output.parent / "history"
    history.mkdir(parents=True, exist_ok=True)
    archive_path = history / ("dental_canonical_" + digest[:16] + ".zip")
    if not archive_path.exists():
        with tempfile.TemporaryDirectory(prefix="archive-", dir=history) as tmp:
            pending = Path(tmp) / "snapshot.zip"
            with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
                archive.writestr("dental_canonical_v1.lock.json", old_lock)
                for path in sorted(output.rglob("*")):
                    if path.is_file():
                        archive.write(path, "dental_canonical/" + path.relative_to(output).as_posix())
            with zipfile.ZipFile(pending) as archive:
                if archive.testzip() or hashlib_sha256(archive.read("dental_canonical/manifest.jsonl")) != digest:
                    raise ValueError("Could not verify the historical snapshot")
            os.replace(pending, archive_path)
    else:
        with zipfile.ZipFile(archive_path) as archive:
            if (hashlib_sha256(archive.read("dental_canonical/manifest.jsonl")) != digest
                    or archive.read("dental_canonical_v1.lock.json") != old_lock):
                raise ValueError("Existing historical snapshot does not match the official lock")
    return old_lock, archive_path


def hashlib_sha256(data):
    import hashlib
    return hashlib.sha256(data).hexdigest()


def replace_official(stage, output, records):
    if output.resolve() != OFFICIAL_ROOT.resolve() or not output.is_dir():
        raise ValueError("Refresh requires the existing official output")
    export = json.loads((stage / "export.json").read_text(encoding="utf8"))
    provenance = json.loads((stage / "provenance.json").read_text(encoding="utf8"))
    lock = frozen_contract(export, provenance, records)
    validate_frozen_contract(export, provenance, records, lock)
    old_lock, archive_path = archive_official(output)
    print(f"Archived previous official export to {archive_path}", flush=True)
    backup = Path(tempfile.mkdtemp(prefix=".dental_canonical_previous-", dir=output.parent)).resolve()
    if backup.parent != output.parent.resolve() or not backup.name.startswith(".dental_canonical_previous-"):
        raise ValueError("Unexpected backup location")
    backup.rmdir()
    lock_temp = None
    moved_old = moved_new = False
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=OFFICIAL_LOCK.parent,
                                         prefix=".dental-lock-", suffix=".tmp", delete=False) as stream:
            lock_temp = Path(stream.name)
            json.dump(lock, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(output, backup)
        moved_old = True
        os.replace(stage, output)
        moved_new = True
        os.replace(lock_temp, OFFICIAL_LOCK)
        validate_export(output, verify_images=False)
    except Exception:
        if moved_new:
            os.replace(output, stage)
        if moved_old:
            os.replace(backup, output)
            OFFICIAL_LOCK.write_bytes(old_lock)
        raise
    finally:
        if lock_temp and lock_temp.exists():
            lock_temp.unlink()
    # The archived copy has been verified, and this is the exact directory we moved.
    if backup.parent == output.parent.resolve() and backup.name.startswith(".dental_canonical_previous-") and not backup.is_symlink():
        shutil.rmtree(backup)
    else:
        raise ValueError(f"Refusing to remove unexpected backup location: {backup}")


def build(output, seed, refresh_official=False, v2=False):
    output = output.resolve()
    if refresh_official and (output != OFFICIAL_ROOT.resolve() or not output.is_dir()):
        raise ValueError("--refresh-official requires the existing official output")
    if output.exists() and not refresh_official:
        raise FileExistsError(f"{output} already exists. Verify it or choose a different output.")
    if output == OFFICIAL_ROOT.resolve() and not refresh_official:
        raise ValueError("Use --refresh-official to replace the official dataset and lock")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        inputs = Inputs(stack, v2_policy=v2)
        fingerprints = inputs.fingerprints()
        print("Building photo groups and merging source annotations", flush=True)
        records = build_records(inputs, assign_pooled, seed, progress=lambda s: print(s, flush=True))
        print("Checking proposed splits for additional geometric matches", flush=True)
        if v2:
            print("Validating saved exact and geometric family links", flush=True)
            links = validate_saved_photo_graph(records, inputs)
        else:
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
                    "qwen_enabled": False, "pseudo_labels_enabled": True,
                    "annotation_policy": ("V2 fixed source/class ownership; one owner per family/class, no cross-source box unions. "
                        "School-normal and healthy-gingiva images are all-zero disease controls with image-level normal labels."
                        if v2 else "Source boxes plus existing school teacher boxes in training only. "
                        "Combined calculus/stain labels are a noisy calculus proxy."),
                    "normal_image_level_label": "normal is not a YOLO box class; see provenance image_labels" if v2 else None}
        with tempfile.TemporaryDirectory(prefix=output.name + ".building-", dir=output.parent) as tmp:
            stage = Path(tmp) / "dataset"
            stage.mkdir()
            write_export(stage, output, records, ImageMaterializer(), inputs, links, metadata,
                         policy=V2_POLICY if v2 else "dental-canonical-v1")
            validate_export(stage, destination=output, check_lock=False)
            if refresh_official:
                replace_official(stage, output, records)
            else:
                os.replace(stage, output)
    result = validate_export(output, verify_images=False,
                             check_lock=not (v2 and output.resolve() == OFFICIAL_V2_ROOT.resolve()))
    if v2 and output.resolve() == OFFICIAL_V2_ROOT.resolve():
        export = json.loads((output / "export.json").read_text(encoding="utf8"))
        provenance = json.loads((output / "provenance.json").read_text(encoding="utf8"))
        lock = frozen_contract(export, provenance, records)
        OFFICIAL_V2_LOCK.parent.mkdir(parents=True, exist_ok=True)
        OFFICIAL_V2_LOCK.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf8")
        result = validate_export(output, verify_images=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--v2", action="store_true", help="Build the separate official V2 dataset and lock")
    parser.add_argument("--verify", action="store_true", help="Verify an existing export and image hashes")
    parser.add_argument("--refresh-official", action="store_true", help="Archive and replace the official export and lock")
    args = parser.parse_args()
    output = args.output or (OFFICIAL_V2_ROOT if args.v2 else DEFAULT)
    if args.v2 and args.refresh_official:
        parser.error("--v2 creates its own output and cannot refresh V1")
    if args.verify and args.refresh_official:
        parser.error("--verify and --refresh-official cannot be used together")
    result = validate_export(output) if args.verify else build(output, args.seed, args.refresh_official, args.v2)
    print(result)


if __name__ == "__main__":
    main()
