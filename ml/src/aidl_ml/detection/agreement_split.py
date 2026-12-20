"""Build a versioned, disagreement-filtered split and a shared-image label view."""

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import yaml
from PIL import Image

from aidl_ml.datasets.manifest import ImageStore
from aidl_ml.detection import CLASSES
from aidl_ml.detection.data import SOURCE_SCOPES, sha, yolo_line
from aidl_ml.detection.family_merge import merge_family_refined
from aidl_ml.detection.quality import inspect_boxes, inspect_evidence
from aidl_ml.detection.quality_view import deduplicate

POLICY = "aligned-family-agreement-v1"
SPLITS = ("train", "valid", "test")
DISAGREEMENTS = {"possible_label_conflict", "source_extent_disagreement"}


def disagreement_flags(annotations, unresolved, registry_row):
    """Use the existing cross-source conflict and extent rules at family level."""
    # Image dimensions only affect size warnings, which are not disagreement flags.
    flags = inspect_boxes(annotations, (640, 640))
    flags += inspect_evidence(
        {"source_annotations": annotations, "unresolved_source_evidence": unresolved}, registry_row)
    return [f for f in flags if f["reason"] in DISAGREEMENTS and len(set(f["sources"])) > 1]


def build_split(registry, parent, output):
    """Keep v3 assignments for accepted families and record every exclusion."""
    if output.exists():
        raise FileExistsError(output)
    run = json.loads((parent / "run.json").read_text(encoding="utf8"))
    if run["version"] != 3 or sha(registry) != run["registry_sha256"]:
        raise ValueError("Expected the frozen v3 registry")
    families = {}
    for split in SPLITS:
        path = parent / (split + ".jsonl")
        if sha(path) != run["files_sha256"][path.name]:
            raise ValueError(f"Changed parent split: {split}")
        with path.open(encoding="utf8") as stream:
            for row in map(json.loads, stream):
                ident = row["image_id"]
                if ident in families:
                    raise ValueError(f"Family crosses splits: {ident}")
                families[ident] = (split, row)

    output.parent.mkdir(parents=True, exist_ok=True)
    counts = {s: Counter() for s in SPLITS}
    seen = set()
    with tempfile.TemporaryDirectory(prefix=output.name + ".building-", dir=output.parent) as tmp:
        stage = Path(tmp) / "split"
        stage.mkdir()
        files = {s: (stage / (s + ".jsonl")).open("w", encoding="utf8", newline="\n") for s in SPLITS}
        try:
            with (stage / "excluded.jsonl").open("w", encoding="utf8", newline="\n") as excluded:
                with registry.open(encoding="utf8") as stream:
                    for entry in map(json.loads, stream):
                        ident = entry["image_id"]
                        if ident not in families:
                            continue
                        if ident in seen:
                            raise ValueError(f"Duplicate registry family: {ident}")
                        seen.add(ident)
                        split, row = families[ident]
                        if entry["sha256"] != row["sha256"]:
                            raise ValueError(f"Registry hash mismatch: {ident}")
                        boxes, _, unresolved = merge_family_refined(entry["evidence"], row["annotations"])
                        boxes, _ = deduplicate(boxes)
                        flags = disagreement_flags(boxes, unresolved, entry)
                        counts[split]["original_families"] += 1
                        if flags:
                            counts[split]["excluded_families"] += 1
                            reasons = sorted({f["reason"] for f in flags})
                            for reason in reasons:
                                counts[split]["excluded/" + reason] += 1
                            excluded.write(json.dumps({"image_id": ident, "parent_split": split,
                                                       "sha256": row["sha256"], "flags": flags}) + "\n")
                            continue
                        if not boxes:
                            raise ValueError(f"No merged source boxes: {ident}")
                        counts[split]["kept_families"] += 1
                        counts[split]["boxes"] += len(boxes)
                        for target in sorted({a["target"] for a in boxes}):
                            counts[split]["class/" + target] += 1
                        sources = sorted({e["source"] for e in entry["evidence"]
                                          if e["source"] != "school" and any(
                                              a["target"] in CLASSES and a["kind"] != "pseudo"
                                              for a in (e.get("projected") or []))})
                        scope = sorted(set().union(*(set(SOURCE_SCOPES.get(s, [])) for s in sources)))
                        result = {**row, "annotations": boxes, "sources": sources,
                                  "coverage_assumed": scope, "unresolved_source_evidence": unresolved}
                        files[split].write(json.dumps(result) + "\n")
        finally:
            for file in files.values():
                file.close()
        if seen != set(families):
            raise ValueError("Registry is missing parent families")
        summary = {"policy": POLICY, "seed": run["seed"], "counts": counts,
                   "rule": "Exclude the entire family for cross-source possible label conflicts "
                           "or source extent disagreements, at review or critical severity.",
                   "note": "Original assignments are retained. Exclusion reasons can overlap. "
                           "Flags are heuristic and do not establish clinical error."}
        (stage / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf8")
        hashes = {p.name: sha(p) for p in sorted(stage.iterdir())}
        (stage / "run.json").write_text(json.dumps({
            "version": 1, "policy": POLICY, "seed": run["seed"],
            "registry_sha256": sha(registry), "parent_run_sha256": sha(parent / "run.json"),
            "builder_sha256": sha(Path(__file__)), "files_sha256": hashes,
        }, indent=2), encoding="utf8")
        os.replace(stage, output)
    return summary


def read_split(split_dir):
    run = json.loads((split_dir / "run.json").read_text(encoding="utf8"))
    if run["policy"] != POLICY:
        raise ValueError("Expected an agreement-filtered split")
    for name, digest in run["files_sha256"].items():
        if sha(split_dir / name) != digest:
            raise ValueError(f"Changed split file: {name}")
    rows = {}
    for split in SPLITS:
        with (split_dir / (split + ".jsonl")).open(encoding="utf8") as stream:
            for row in map(json.loads, stream):
                ident = row["image_id"]
                if ident in rows:
                    raise ValueError(f"Repeated family: {ident}")
                rows[ident] = (split, row)
    return rows


def view_hashes(root, images, rows):
    labels_hash, images_hash = hashlib.sha256(), hashlib.sha256()
    with ExitStack() as stack:
        stores = {}
        for ident, (split, image) in sorted(images.items()):
            label = root / "labels" / split / (ident + ".txt")
            label_hash, image_hash = sha(label), sha(image)
            row = rows[ident][1]
            if image_hash != row["sha256"]:
                # The original exporter converts some rasters to PNG. Verify
                # those against the source bytes and stored raster pixels.
                ref = row.get("image_ref")
                if not ref:
                    raise ValueError(f"Changed source image: {ident}")
                if ref["path"] not in stores:
                    stores[ref["path"]] = stack.enter_context(ImageStore(Path(ref["path"])))
                store = stores[ref["path"]]
                with store.open(ref["member"]) as raw:
                    source_hash = hashlib.file_digest(raw, "sha256").hexdigest()
                with Image.open(image) as exported, store.image(ref["member"]) as original:
                    if (source_hash != row["sha256"] or exported.size != original.size
                            or exported.convert("RGB").tobytes() != original.tobytes()):
                        raise ValueError(f"Changed source image: {ident}")
            for accumulator, digest in ((labels_hash, label_hash), (images_hash, image_hash)):
                accumulator.update(f"{split}:{ident}:{digest}\n".encode("ascii"))
    return {"labels": labels_hash.hexdigest(), "images": images_hash.hexdigest(),
            "dataset": sha(root / "dataset.yaml"), "provenance": sha(root / "provenance.json"),
            "lists": {s: sha(root / (s + ".txt")) for s in SPLITS}}


def export_view(split_dir, base, output):
    """Write labels and image lists without copying the existing image files."""
    split_dir, base, output = split_dir.resolve(), base.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(output)
    rows = read_split(split_dir)
    run = json.loads((split_dir / "run.json").read_text(encoding="utf8"))
    base_export = json.loads((base / "export.json").read_text(encoding="utf8"))
    if base_export["include_pseudo"] or base_export["split_run_sha256"] != run["parent_run_sha256"]:
        raise ValueError("Expected the matching source-only v3 export")
    images = {}
    for split in SPLITS:
        for image in (base / "images" / split).iterdir():
            if image.is_file():
                if image.stem in images:
                    raise ValueError("Duplicate source image")
                images[image.stem] = (split, image)
    images = {ident: images[ident] for ident in rows if ident in images}
    if set(images) != set(rows) or any(images[i][0] != rows[i][0] for i in rows):
        raise ValueError("Source images do not match the frozen assignments")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=output.name + ".building-", dir=output.parent) as tmp:
        stage = Path(tmp) / "view"
        stage.mkdir()
        provenance = {}
        for split in SPLITS:
            (stage / "labels" / split).mkdir(parents=True)
            paths = []
            for ident, (assigned, row) in rows.items():
                if assigned != split:
                    continue
                paths.append(images[ident][1].as_posix())
                annotations = row["annotations"]
                (stage / "labels" / split / (ident + ".txt")).write_text(
                    "\n".join(yolo_line(a["target"], a["box"]) for a in annotations) + "\n", encoding="utf8")
                provenance[ident] = {"split": split, "sources": row["sources"],
                    "coverage_assumed": row["coverage_assumed"], "supervision": row["supervision"],
                    "source_annotations": annotations}
            (stage / (split + ".txt")).write_text("\n".join(sorted(paths)) + "\n", encoding="utf8")
        (stage / "provenance.json").write_text(json.dumps(provenance), encoding="utf8")
        config = {"path": output.as_posix(), "train": (output / "train.txt").as_posix(),
                  "val": (output / "valid.txt").as_posix(), "test": (output / "test.txt").as_posix(),
                  "names": list(CLASSES)}
        (stage / "dataset.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf8")
        fingerprint = view_hashes(stage, images, rows)
        report = {"policy": POLICY, "include_pseudo": False, "image_source": base.as_posix(),
                  "base_export_sha256": sha(base / "export.json"), "split_dir": split_dir.as_posix(),
                  "split_run_sha256": sha(split_dir / "run.json"), "fingerprint": fingerprint}
        (stage / "export.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        os.replace(stage, output)
    return report


def validate_view(data):
    root = data.resolve().parent
    if data.resolve() != root / "dataset.yaml":
        raise ValueError("Use the agreement view's dataset.yaml")
    report = json.loads((root / "export.json").read_text(encoding="utf8"))
    if report["policy"] != POLICY:
        raise ValueError("Expected agreement-filtered view")
    base, split_dir = Path(report["image_source"]), Path(report["split_dir"])
    if sha(base / "export.json") != report["base_export_sha256"] or sha(split_dir / "run.json") != report["split_run_sha256"]:
        raise ValueError("Parent export or split changed")
    rows = read_split(split_dir)
    images = {}
    for split in SPLITS:
        paths = [Path(p) for p in (root / (split + ".txt")).read_text(encoding="utf8").splitlines() if p]
        for image in paths:
            ident = image.stem
            if (ident in images or ident not in rows or rows[ident][0] != split
                    or image.parent.resolve() != (base / "images" / split).resolve()):
                raise ValueError("Image is duplicated or outside its assigned split")
            images[ident] = (split, image)
    if set(images) != set(rows) or view_hashes(root, images, rows) != report["fingerprint"]:
        raise ValueError("Agreement view or images changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("--registry", type=Path, default=Path("data/curated/dental_registry_v1/manifest.jsonl"))
    build.add_argument("--parent", type=Path, default=Path("data/splits/dental_family_v3"))
    build.add_argument("--output", type=Path, required=True)
    view = commands.add_parser("view")
    view.add_argument("--split-dir", type=Path, required=True)
    view.add_argument("--base", type=Path, default=Path("data/detection/v3_source"))
    view.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = (build_split(args.registry, args.parent, args.output) if args.command == "build"
              else export_view(args.split_dir, args.base, args.output))
    print(json.dumps(result if args.command == "build" else {"policy": result["policy"]}, indent=2))


if __name__ == "__main__":
    main()
