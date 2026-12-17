"""Join the Drive HI Bogi selection to the pinned public COCO export."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZIP_STORED, ZipFile

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

from aidl_ml.dataset_screen import compute_dhash, hamming_distance, sha256_file
from aidl_ml.datasets.manifest import safe_relative

SPLITS = ("train", "valid", "test")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def orientation_hashes(data: bytes) -> list[int]:
    with Image.open(io.BytesIO(data)) as image:
        image = image.convert("RGB")
        result = []
        for angle in (0, 90, 180, 270):
            rotated = image.rotate(angle, expand=True)
            result.append(compute_dhash(rotated))
            result.append(compute_dhash(ImageOps.mirror(rotated)))
        return result


def read_source(archive: ZipFile) -> dict[str, dict]:
    records = {}
    for split in SPLITS:
        data = json.loads(archive.read(f"{split}/_annotations.coco.json"))
        categories = {c["id"]: c["name"] for c in data["categories"]}
        boxes = defaultdict(list)
        for annotation in data["annotations"]:
            grade = categories[annotation["category_id"]]
            if grade not in {f"D{i}" for i in range(7)}:
                raise ValueError(f"Unexpected annotation category {grade}")
            boxes[annotation["image_id"]].append((grade, annotation["bbox"]))
        image_ids = set()
        for image in data["images"]:
            if image["id"] in image_ids:
                raise ValueError("Duplicate image ID")
            image_ids.add(image["id"])
            name = safe_relative(image["file_name"])
            if "/" in name or name in records:
                raise ValueError("Expected unique image basenames")
            findings = boxes.pop(image["id"], [])
            for _, (x, y, w, h) in findings:
                if not (x >= 0 and y >= 0 and w > 0 and h > 0
                        and x + w <= image["width"] and y + h <= image["height"]):
                    raise ValueError(f"Invalid box for {name}")
            records[name] = {"split": split, "path": f"{split}/{name}", "width": image["width"],
                             "height": image["height"], "boxes": findings}
        if boxes:
            raise ValueError("Annotations refer to missing images")
    return records


def cohort(boxes: list) -> str:
    grades = {grade for grade, _ in boxes}
    if grades & {"D5", "D6"}:
        return "severe"
    if grades & {"D1", "D2", "D3", "D4"}:
        return "mild"
    return "d0" if grades == {"D0"} else "unlabelled"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-zip", type=Path, required=True)
    parser.add_argument("--source-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New or empty directory")
    parser.add_argument("--controls", type=int, default=60, help="Images per extra cohort")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.controls < 1 or (args.output.exists() and any(args.output.iterdir())):
        parser.error("Use positive controls and a new or empty output directory")
    rng = random.Random(args.seed)
    with ZipFile(args.source_zip) as source, ZipFile(args.drive_zip) as drive:
        records = read_source(source)
        names = sorted(safe_relative(n) for n in drive.namelist() if n.startswith("caries/") and not n.endswith("/"))
        selected = []
        hashes = []
        exact = set()
        for path in names:
            name = PurePosixPath(path).name
            if name not in records or cohort(records[name]["boxes"]) != "severe":
                raise ValueError(f"Missing severe source annotation for {name}")
            image = drive.read(path)
            sha = digest(image)
            if sha != digest(source.read(records[name]["path"])):
                raise ValueError(f"Drive and source images differ for {name}")
            if sha in exact:
                raise ValueError(f"Duplicate Drive image {name}")
            exact.add(sha)
            hashes.append(orientation_hashes(image)[0])
            selected.append((name, "drive", image))
        for group in ("mild", "d0"):
            pools = {split: sorted(name for name, rec in records.items()
                                   if rec["split"] == split and cohort(rec["boxes"]) == group)
                     for split in SPLITS}
            for pool in pools.values():
                rng.shuffle(pool)
            added = 0
            while added < args.controls and any(pools.values()):
                for split in SPLITS:
                    while pools[split]:
                        name = pools[split].pop()
                        image = source.read(records[name]["path"])
                        sha = digest(image)
                        variants = orientation_hashes(image)
                        if sha in exact or any(hamming_distance(v, h) <= 6 for v in variants for h in hashes):
                            continue
                        exact.add(sha)
                        hashes.append(variants[0])
                        selected.append((name, group, image))
                        added += 1
                        break
                    if added == args.controls:
                        break
            if added != args.controls:
                raise ValueError(f"Only {added} distinct {group} controls available")
    # Fix a shared exploratory subset before any model is run.
    pilot = set()
    for group, limit in (("drive", 60), ("mild", 30), ("d0", 30)):
        candidates = sorted(name for name, kind, _ in selected if kind == group)
        pilot.update(rng.sample(candidates, min(limit, len(candidates))))
    args.output.mkdir(parents=True, exist_ok=True)
    images, annotations, manifest = [], [], []
    with ZipFile(args.output / "images.zip", "w", compression=ZIP_STORED) as archive:
        for image_id, (name, group, image) in enumerate(selected, 1):
            rec = records[name]
            archive.writestr(rec["path"], image)
            with Image.open(io.BytesIO(image)) as raster:
                if raster.size != (rec["width"], rec["height"]):
                    raise ValueError(f"Image dimensions disagree for {name}")
            images.append({"id": image_id, "file_name": rec["path"], "width": rec["width"], "height": rec["height"]})
            grades = Counter(grade for grade, _ in rec["boxes"])
            for grade, box in rec["boxes"]:
                if grade == "D0":
                    continue
                annotations.append({"id": len(annotations) + 1, "image_id": image_id, "category_id": 1,
                                    "bbox": box, "area": box[2] * box[3], "iscrowd": 0, "icdas": grade})
            manifest.append({"id": image_id, "file_name": rec["path"], "cohort": group,
                             "source_split": rec["split"], "sha256": digest(image), "grades": dict(grades),
                             "pilot": name in pilot})
    reference = {"info": {"description": "HI Bogi source boxes, D1-D6 merged as caries"}, "images": images,
                 "annotations": annotations, "categories": [{"id": 1, "name": "caries"}]}
    metadata = {"seed": args.seed, "drive_sha256": sha256_file(args.drive_zip),
                "source_sha256": sha256_file(args.source_zip), "control_dhash_threshold": 6,
                "images": manifest}
    for filename, data in (("reference.coco.json", reference), ("manifest.json", metadata)):
        (args.output / filename).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(images)} images and {len(annotations)} caries boxes")
    print(Counter(item["cohort"] for item in manifest))


if __name__ == "__main__":
    main()
