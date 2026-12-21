"""Export the frozen pooled split to a local YOLO dataset."""

import argparse
import hashlib
import io
import json
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path

import yaml
from PIL import Image

from aidl_ml.datasets.manifest import ImageStore
from aidl_ml.detection import CLASSES

SOURCE_SCOPES = {
    "hibogi": ["caries"], "kaggle": ["caries", "mouth_ulcer", "tooth_discoloration", "gingivitis"],
    "lesi": ["caries", "calculus", "mouth_ulcer", "gingivitis"],
    "ods": ["caries", "calculus", "plaque"], "autooral": ["mouth_ulcer"],
    "oraltrid": ["mouth_ulcer"], "gingivitisseg": ["gingivitis"],
    "oral_diseases_2": ["caries", "calculus", "hypodontia", "mouth_ulcer", "tooth_discoloration", "gingivitis"],
    "dental_dataset": ["hypodontia", "tooth_discoloration"], "hypodontia": ["hypodontia"],
    "discoloration": ["tooth_discoloration"], "focused_calculus": ["calculus"],
    "focused_discoloration": ["tooth_discoloration"],
    "missing_tooth": ["hypodontia"], "teeth_calculus": ["calculus"],
    "oral_diseases": ["caries", "mouth_ulcer", "tooth_discoloration", "gingivitis"],
    "seer": ["tooth_discoloration", "gingivitis"], "oral_detector": ["mouth_ulcer", "plaque"],
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def yolo_line(target, box):
    x1, y1, x2, y2 = box
    if target not in CLASSES or not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise ValueError("Invalid target or box")
    return f"{CLASSES.index(target)} {(x1+x2)/2:.8f} {(y1+y2)/2:.8f} {x2-x1:.8f} {y2-y1:.8f}"


def materialize_image(store, ref, expected_sha, destination):
    with store.open(ref["member"]) as raw:
        content = raw.read()
    if hashlib.sha256(content).hexdigest() != expected_sha:
        raise ValueError(f"Image hash mismatch: {destination.name}")
    with Image.open(io.BytesIO(content)) as image:
        extension = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "BMP": ".bmp"}.get(image.format)
        # Preserve stored raster coordinates even for EXIF-rotated images.
        if extension and image.getexif().get(274, 1) == 1:
            destination.with_suffix(extension).write_bytes(content)
        else:
            image.convert("RGB").save(destination.with_suffix(".png"))


def export(split_dir, output, allow_experimental=False):
    run = json.loads((split_dir / "run.json").read_text(encoding="utf8"))
    if run.get("version") == 3:
        hashes = run["files_sha256"]
    elif allow_experimental and run.get("policy") in {
        "experimental_regrouped_candidates_v1", "experimental_regrouped_candidates_v2",
        "experimental_color_screened_v1",
        "experimental_padding_strict_v1", "experimental_padding_family_preferred_v1",
    }:
        hashes = run["outputs"]
    else:
        raise ValueError("Use frozen pooled v3 or explicitly enable the experimental grouped view")
    if not {"train.jsonl", "valid.jsonl", "test.jsonl"}.issubset(hashes):
        raise ValueError("Split manifest is missing required checksums")
    for name, expected in hashes.items():
        if sha(split_dir / name) != expected:
            raise ValueError(f"Split checksum mismatch: {name}")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=output.name + ".building-", dir=output.parent))
    seen, provenance = set(), {}
    with ExitStack() as stack:
        stores = {}
        for split in ("train", "valid", "test"):
            dest = split
            images, labels = stage / "images" / dest, stage / "labels" / dest
            images.mkdir(parents=True, exist_ok=True)
            labels.mkdir(parents=True, exist_ok=True)
            with (split_dir / (split + ".jsonl")).open(encoding="utf8") as stream:
                for row in map(json.loads, stream):
                    ident = row["image_id"]
                    if ident in seen or not ident.startswith("img_") or not ident[4:].isalnum():
                        raise ValueError("Duplicate or unsafe image ID")
                    seen.add(ident)
                    ref = row["image_ref"]
                    if ref["path"] not in stores:
                        stores[ref["path"]] = stack.enter_context(ImageStore(Path(ref["path"])))
                    store = stores[ref["path"]]
                    materialize_image(store, ref, row["sha256"], images / ident)
                    anns = row["annotations"]
                    if not anns:
                        raise ValueError("Empty positive record")
                    (labels / (ident + ".txt")).write_text(
                        "\n".join(yolo_line(a["target"], a["box"]) for a in anns) + "\n", encoding="utf8")
                    sources = {a["source"] for a in anns}
                    # Source scopes are candidate coverage assumptions, not verified negatives.
                    scopes = set().union(*(set(SOURCE_SCOPES.get(s, [])) for s in sources))
                    provenance[ident] = {"split": dest, "sources": sorted(sources),
                        "coverage_assumed": sorted(scopes), "supervision": row["supervision"],
                        "ignored_regions": row.get("ignored_regions", []),
                        "source_annotations": anns}
    config = {"path": str(output.resolve()), "train": "images/train", "val": "images/valid",
              "test": "images/test", "names": list(CLASSES)}
    (stage / "dataset.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf8")
    (stage / "provenance.json").write_text(json.dumps(provenance), encoding="utf8")
    (stage / "export.json").write_text(json.dumps({"split_run_sha256": sha(split_dir / "run.json"),
        "experimental": run.get("policy", "").startswith("experimental_"),
        "classes": CLASSES, "include_pseudo": False, "images": len(seen),
        "coverage_note": "Source scopes are assumptions; unlabelled findings remain unknown."}, indent=2), encoding="utf8")
    os.replace(stage, output)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split-dir", type=Path, default=Path("data/splits/dental_family_v3"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--allow-experimental", action="store_true")
    args = p.parse_args()
    export(args.split_dir, args.output, args.allow_experimental)


if __name__ == "__main__":
    main()
