"""Verify the exported files against the frozen split and report coverage."""

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from PIL import Image

from aidl_ml.datasets.manifest import ImageStore
from aidl_ml.detection import CLASSES
from aidl_ml.detection.data import SOURCE_SCOPES, sha, yolo_line


def audit(split_dir, export_dir, registry):
    run = json.loads((split_dir / "run.json").read_text(encoding="utf8"))
    if sha(registry) != run["registry_sha256"]:
        raise ValueError("Changed frozen registry")
    for file, expected in run["files_sha256"].items():
        if sha(split_dir / file) != expected:
            raise ValueError(f"Changed frozen file {file}")
    export = json.loads((export_dir / "export.json").read_text(encoding="utf8"))
    if export["split_run_sha256"] != sha(split_dir / "run.json") or export["include_pseudo"]:
        raise ValueError("Expected the source-only frozen export")
    provenance = json.loads((export_dir / "provenance.json").read_text(encoding="utf8"))
    assignments = {r["image_id"]: r for r in map(json.loads,
        (split_dir / "assignments.jsonl").read_text(encoding="utf8").splitlines())}
    seen, splits, source_boxes, stores = set(), {}, {}, {}
    stack = ExitStack()
    try:
        return _audit_splits(split_dir, export_dir, run, provenance, assignments, seen,
                             splits, source_boxes, stores, stack)
    finally:
        stack.close()


def _audit_splits(split_dir, export_dir, run, provenance, assignments, seen,
                  splits, source_boxes, stores, stack):
    for split in ("train", "valid", "test"):
        images = {p.stem: p for p in (export_dir / "images" / split).iterdir() if p.is_file()}
        if len(images) != len(list((export_dir / "images" / split).iterdir())):
            raise ValueError("Duplicate image stems")
        counts, boxes, count = Counter(), Counter(), 0
        for row in map(json.loads, (split_dir / (split + ".jsonl")).read_text(encoding="utf8").splitlines()):
            ident = row["image_id"]
            if ident in seen or ident not in images or assignments[ident]["split"] != split:
                raise ValueError(f"Invalid family assignment: {ident}")
            seen.add(ident)
            image = images.pop(ident)
            if sha(image) != row["sha256"]:
                ref = row["image_ref"]
                if ref["path"] not in stores:
                    stores[ref["path"]] = stack.enter_context(ImageStore(Path(ref["path"])))
                store = stores[ref["path"]]
                with Image.open(image) as exported, store.image(ref["member"]) as original:
                    if exported.size != original.size or exported.convert("RGB").tobytes() != original.tobytes():
                        raise ValueError(f"Changed image: {ident}")
            expected = [yolo_line(a["target"], a["box"]) for a in row["annotations"]]
            actual = (export_dir / "labels" / split / (ident + ".txt")).read_text(encoding="utf8").splitlines()
            if actual != expected or provenance[ident]["split"] != split:
                raise ValueError(f"Changed labels or provenance: {ident}")
            classes = [a["target"] for a in row["annotations"]]
            counts.update(set(classes))
            boxes.update(classes)
            for a in row["annotations"]:
                source_boxes.setdefault(a["source"], Counter()).update([a["target"]])
            count += 1
        if images:
            raise ValueError(f"Unexpected images in {split}")
        splits[split] = {"images": count, "class_images": dict(counts), "boxes": dict(boxes)}
    if [splits[s]["images"] for s in ("train", "valid", "test")] != [9981, 1248, 1248]:
        raise ValueError("Unexpected official split sizes")
    if set(provenance) != seen:
        raise ValueError("Unexpected provenance entries")
    return {"split": "dental_family_v3", "seed": run["seed"], "split_run_sha256": sha(split_dir / "run.json"),
            "registry_sha256": run["registry_sha256"],
            "classes": CLASSES, "splits": splits, "cross_split_family_ids": 0,
            "source_boxes": source_boxes, "assumed_source_scopes": SOURCE_SCOPES,
            "limitations": "Photo families do not establish patient separation. Source scopes do not prove exhaustive annotation."}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split-dir", type=Path, default=Path("data/splits/dental_family_v3"))
    p.add_argument("--export-dir", type=Path, default=Path("data/detection/v3_source"))
    p.add_argument("--registry", type=Path, default=Path("data/curated/dental_registry_v1/manifest.jsonl"))
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    report = audit(args.split_dir, args.export_dir, args.registry)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
