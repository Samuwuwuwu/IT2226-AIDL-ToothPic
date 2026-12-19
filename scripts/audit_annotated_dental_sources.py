"""Audit local spatially annotated dental archives without extracting images.

Run from the repository root with Pillow installed. Outputs stay under data/.
"""

import argparse
import collections
import csv
import hashlib
import io
import json
import random
import xml.etree.ElementTree as ET
import zipfile
from contextlib import ExitStack
from pathlib import Path, PurePosixPath

from PIL import Image, ImageChops, ImageDraw, ImageOps


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
TRANSFORMS = (
    None, Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM,
    Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180,
    Image.Transpose.ROTATE_270, Image.Transpose.TRANSPOSE,
    Image.Transpose.TRANSVERSE,
)
BANDS = ((0, 10), (10, 11), (21, 11), (32, 10), (42, 11), (53, 11))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def preview(data):
    with Image.open(io.BytesIO(data)) as image:
        size = image.size
        image.draft("RGB", (160, 160))
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((160, 160), Image.Resampling.LANCZOS)
        return size, image.copy()


def dhash(image):
    pixels = list(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).getdata())
    value = 0
    for row in range(8):
        for col in range(8):
            value = (value << 1) | (pixels[row * 9 + col] > pixels[row * 9 + col + 1])
    return value


class SimilarityIndex:
    def __init__(self):
        self.bands = collections.defaultdict(list)

    def add(self, image, source, name):
        values = {dhash(image if t is None else image.transpose(t)) for t in TRANSFORMS}
        for value in values:
            for band, (shift, width) in enumerate(BANDS):
                self.bands[band, (value >> shift) & ((1 << width) - 1)].append((value, source, name))

    def find(self, image, exclude_source=None):
        value = dhash(image)
        matches = {}
        for band, (shift, width) in enumerate(BANDS):
            for other, source, name in self.bands.get((band, (value >> shift) & ((1 << width) - 1)), ()):
                if source == exclude_source:
                    continue
                distance = (value ^ other).bit_count()
                if distance <= 5 and (source not in matches or distance < matches[source][0]):
                    matches[source] = (distance, name)
        return matches


def mask_present(image):
    channels = image.convert("RGB").split()
    return ImageChops.lighter(ImageChops.lighter(channels[0], channels[1]), channels[2]).getbbox() is not None


def read_autooral_classes(archive):
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    result = {}
    for name in sorted(n for n in archive.namelist() if n.endswith(".xlsx")):
        split = "train" if "Training" in name else "val" if "Validation" in name else "test"
        with zipfile.ZipFile(io.BytesIO(archive.read(name))) as workbook:
            strings = ["".join(e.itertext()) for e in ET.fromstring(
                workbook.read("xl/sharedStrings.xml")).findall("m:si", ns)]
            rows = ET.fromstring(workbook.read("xl/worksheets/sheet1.xml")).findall(".//m:row", ns)
            def cells(row):
                values = []
                for cell in row:
                    value = cell.findtext("m:v", default="", namespaces=ns)
                    values.append(strings[int(value)] if cell.get("t") == "s" else value)
                return values
            header = cells(rows[0])
            for row in rows[1:]:
                values = cells(row)
                if len(values) >= 7:
                    result[split, values[1]] = [header[i] for i in range(2, 7) if values[i] == "1"]
    return result


def archive_pairs(archives):
    with zipfile.ZipFile(archives / "Autooral.zip") as archive:
        classes = read_autooral_classes(archive)
        names = set(archive.namelist())
        for name in sorted(n for n in names if "/data_" in n and n.endswith(".png")):
            split = name.split("/")[1].lower()
            mask = name.replace("/data_", "/mask_")
            if mask not in names:
                raise ValueError(f"Missing mask for {name}")
            label = classes[split, PurePosixPath(name).stem]
            yield "Autooral", name, archive.read(name), mask, archive.read(mask), label, split, "mask"

    with zipfile.ZipFile(archives / "ODS_dataset.zip") as archive:
        names = set(archive.namelist())
        for name in sorted(n for n in names if "/img/" in n and PurePosixPath(n).suffix.lower() in IMAGE_SUFFIXES):
            folder = name.split("/")[1]
            stem = str(PurePosixPath(name.replace("/img/", "/label/")).with_suffix(""))
            matches = [n for n in (stem + ".png", stem + ".jpg") if n in names]
            if len(matches) != 1:
                raise ValueError(f"Ambiguous or missing mask for {name}: {matches}")
            mask = matches[0]
            yield "ODS", name, archive.read(name), mask, archive.read(mask), [folder], "", "mask"

    with zipfile.ZipFile(archives / "OralTriD.zip") as archive:
        names = set(archive.namelist())
        rows = csv.DictReader(io.StringIO(archive.read("OralTriD/train_val_split.csv").decode("utf-8-sig")))
        splits = {row["ID"]: row["Split"] for row in rows}
        for name in sorted(n for n in names if "/Annotations/" in n and n.endswith(".json")):
            stem = PurePosixPath(name).stem
            image = name.replace("/Annotations/", "/Images/").removesuffix(".json") + ".jpg"
            if image not in names:
                raise ValueError(f"Missing image for {name}")
            yield "OralTriD", image, archive.read(image), name, archive.read(name), [stem.split("-")[0]], splits.get(stem, ""), "polygon"


def render_sheet(path, samples):
    width, height, columns = 270, 225, 4
    canvas = Image.new("RGB", (width * columns, height * ((len(samples) + columns - 1) // columns)), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (name, raw, annotation, kind) in enumerate(samples):
        with Image.open(io.BytesIO(raw)) as source:
            image = source.convert("RGBA")
        if kind == "mask":
            with Image.open(io.BytesIO(annotation)) as source:
                mask = source.convert("L").point(lambda p: 125 if p else 0)
            overlay = Image.new("RGBA", image.size, (255, 45, 40, 0))
            overlay.putalpha(mask)
            image = Image.alpha_composite(image, overlay)
        else:
            data = json.loads(annotation)
            overlay = Image.new("RGBA", image.size)
            pen = ImageDraw.Draw(overlay)
            for shape in data["shapes"]:
                points = [tuple(p) for p in shape["points"]]
                if shape.get("shape_type") == "polygon" and len(points) >= 3:
                    pen.polygon(points, fill=(255, 45, 40, 100), outline=(255, 45, 40, 230))
            image = Image.alpha_composite(image, overlay)
        image.thumbnail((width - 8, height - 30), Image.Resampling.LANCZOS)
        x, y = i % columns * width, i // columns * height
        canvas.paste(image.convert("RGB"), (x + (width - image.width) // 2, y))
        draw.text((x + 4, y + height - 25), name[-38:], fill="black")
    canvas.save(path, quality=88)


def render_reference_matches(path, records, archives, kaggle):
    references = {"school", "kaggle", "hibogi", "Autooral", "ODS", "OralTriD"}
    matches = [(row, source, match) for row in records
               for source, match in row["near_matches"].items()
               if source in references and source != row["source"] and source not in row["exact_sources"]]
    if not matches:
        return
    matches = matches[:40]
    with ExitStack() as stack:
        sources = {
            "school": stack.enter_context(zipfile.ZipFile("data/dataset.zip")),
            "hibogi": stack.enter_context(zipfile.ZipFile("data/external/hibogi/source_mirror.zip")),
            "Autooral": stack.enter_context(zipfile.ZipFile(archives / "Autooral.zip")),
            "ODS": stack.enter_context(zipfile.ZipFile(archives / "ODS_dataset.zip")),
            "OralTriD": stack.enter_context(zipfile.ZipFile(archives / "OralTriD.zip")),
        }
        canvas = Image.new("RGB", (600, 240 * len(matches)), "white")
        draw = ImageDraw.Draw(canvas)
        for i, (row, source, (distance, name)) in enumerate(matches):
            left = sources[row["source"]].read(row["image"])
            right = (kaggle / name).read_bytes() if source == "kaggle" else sources[source].read(name)
            for column, raw in enumerate((left, right)):
                _, image = preview(raw)
                image.thumbnail((280, 200), Image.Resampling.LANCZOS)
                canvas.paste(image, (column * 300 + (300 - image.width) // 2, i * 240))
            draw.text((5, i * 240 + 204), f"{row['source']} {row['labels']} / {source}, d={distance}", fill="black")
        canvas.save(path, quality=88)


def quality_summary(records):
    result = {}
    for source in sorted({r["source"] for r in records}):
        rows = [r for r in records if r["source"] == source]
        groups = collections.defaultdict(list)
        for row in rows:
            groups[row["image_sha256"]].append(row)
        duplicates = [g for g in groups.values() if len(g) > 1]
        labels = {}
        for label in sorted({label for r in rows for label in r["labels"]}):
            subset = [r for r in rows if label in r["labels"] and r["nonempty"]]
            labels[label] = {
                "nonempty_images": len(subset),
                "unique_nonempty_hashes": len({r["image_sha256"] for r in subset}),
            }
        result[source] = {
            "images": len(rows), "unique_hashes": len(groups),
            "nonempty_images": sum(r["nonempty"] for r in rows),
            "unique_nonempty_hashes": len({r["image_sha256"] for r in rows if r["nonempty"]}),
            "duplicate_groups": len(duplicates),
            "duplicate_groups_with_conflicting_presence": sum(len({r["nonempty"] for r in g}) > 1 for g in duplicates),
            "duplicate_groups_with_different_labels": sum(len({tuple(r["labels"]) for r in g}) > 1 for g in duplicates),
            "duplicate_groups_crossing_source_splits": sum(len({r["split"] for r in g}) > 1 for g in duplicates),
            "exact_reference_matches": {s: sum(s in r["exact_sources"] for r in rows) for s in ("school", "kaggle", "hibogi")},
            "near_reference_candidates": {s: sum(s in r["near_matches"] and s not in r["exact_sources"] for r in rows) for s in ("school", "kaggle", "hibogi")},
            "labels": labels,
        }
    return result


def coverage_estimate(records):
    school = collections.defaultdict(set)
    names = {
        "calculus": "calculus", "caries": "caries", "hypodontia": "hypodontia",
        "mouth ulcer": "mouth_ulcer", "normal": "normal",
        "tooth discoloration": "tooth_discoloration",
    }
    with zipfile.ZipFile("data/dataset.zip") as archive:
        for name in archive.namelist():
            if PurePosixPath(name).suffix.lower() in IMAGE_SUFFIXES:
                label = names[name.split("/")[1].lower()]
                school[label].add(digest(archive.read(name)))
    mappings = {
        "ODS/Calculus": ("ODS", {"Calculus"}),
        "Autooral/aphthous": ("Autooral", {
            "Herpes-like Aphthous Ulcers", "Mild aphthous ulcers", "Severe aphthous ulcers"}),
        "OralTriD/OBU": ("OralTriD", {"OBU"}),
    }
    result = {"school_unique_hashes_by_folder": {k: len(v) for k, v in sorted(school.items())},
              "candidate_unique_hashes": {}}
    used = set()
    for name, (source, labels) in mappings.items():
        groups = collections.defaultdict(list)
        for row in records:
            if row["source"] == source:
                groups[row["image_sha256"]].append(row)
        clean = {key for key, group in groups.items()
                 if all(r["nonempty"] and r["labels"] and set(r["labels"]) <= labels
                        and r["invalid_shapes"] in (None, 0)
                        and not set(r["exact_sources"]) & {"school", "kaggle", "hibogi"}
                        for r in group)}
        result["candidate_unique_hashes"][name] = len(clean - used)
        used.update(clean)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=Path("data/external/research_candidates"))
    parser.add_argument("--output", type=Path, default=Path("data/external/research_candidates/audit"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    index = SimilarityIndex()
    exact = collections.defaultdict(set)
    with zipfile.ZipFile("data/dataset.zip") as archive:
        for name in sorted(n for n in archive.namelist() if PurePosixPath(n).suffix.lower() in IMAGE_SUFFIXES):
            raw = archive.read(name)
            key = digest(raw)
            if "school" not in exact[key]:
                _, image = preview(raw)
                index.add(image, "school", name)
            exact[key].add("school")
    kaggle = Path("data/external/kaggle_oral_diseases_annotated_v3")
    for line in (kaggle / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = row["image_sha256"]
        if "kaggle" not in exact[key]:
            raw = (kaggle / row["image"]).read_bytes()
            if digest(raw) != key:
                raise ValueError(f"Hash mismatch for {row['image']}")
            _, image = preview(raw)
            index.add(image, "kaggle", row["image"])
        exact[key].add("kaggle")

    with zipfile.ZipFile("data/external/hibogi/source_mirror.zip") as archive:
        for name in sorted(n for n in archive.namelist() if PurePosixPath(n).suffix.lower() in IMAGE_SUFFIXES):
            raw = archive.read(name)
            key = digest(raw)
            if "hibogi" not in exact[key]:
                _, image = preview(raw)
                index.add(image, "hibogi", name)
            exact[key].add("hibogi")

    counts = collections.defaultdict(collections.Counter)
    records = []
    sample_pools = collections.defaultdict(list)
    sample_seen = collections.Counter()
    rng = random.Random(42)
    for source, name, raw, annotation_name, annotation, labels, split, kind in archive_pairs(args.archives):
        size, image = preview(raw)
        key = digest(raw)
        if kind == "mask":
            with Image.open(io.BytesIO(annotation)) as mask:
                valid_size = mask.size == size
                positive = mask_present(mask)
            shape_count = None
            invalid_shapes = None
            shape_labels = None
        else:
            data = json.loads(annotation)
            valid_size = (data["imageWidth"], data["imageHeight"]) == size
            shapes = data["shapes"]
            shape_count = len(shapes)
            def valid_polygon(shape):
                points = shape.get("points", [])
                return (shape.get("shape_type") == "polygon" and len(points) >= 3
                        and all(0 <= x <= size[0] and 0 <= y <= size[1] for x, y in points))
            invalid_shapes = sum(not valid_polygon(s) for s in shapes)
            positive = any(valid_polygon(s) for s in shapes)
            shape_labels = dict(collections.Counter(s["label"] for s in shapes))
        near = index.find(image)
        exact_sources = sorted(exact.get(key, ()))
        row = {
            "source": source, "image": name, "annotation": annotation_name,
            "labels": labels, "split": split, "image_sha256": key,
            "annotation_sha256": digest(annotation), "size": size,
            "size_matches": valid_size, "nonempty": positive, "shapes": shape_count,
            "invalid_shapes": invalid_shapes, "shape_labels": shape_labels,
            "exact_sources": exact_sources, "near_matches": near,
        }
        records.append(row)
        for label in labels or ["unclassified"]:
            counter = counts[source, label]
            counter["images"] += 1
            counter["nonempty"] += int(positive)
            counter["size_mismatch"] += int(not valid_size)
            for match in ("school", "kaggle", "hibogi"):
                counter[f"exact_{match}"] += int(match in exact_sources)
                counter[f"near_{match}"] += int(match in near and match not in exact_sources)
        if positive:
            for label in labels:
                pool_key = source, label
                sample_seen[pool_key] += 1
                position = len(sample_pools[pool_key]) if sample_seen[pool_key] <= 4 else rng.randrange(sample_seen[pool_key])
                if position < 4:
                    small_annotation = annotation
                    if kind == "polygon":
                        small_annotation = json.dumps({"shapes": shapes}).encode("utf-8")
                    sample = (name, raw, small_annotation, kind)
                    if position == len(sample_pools[pool_key]):
                        sample_pools[pool_key].append(sample)
                    else:
                        sample_pools[pool_key][position] = sample
        if source not in exact[key]:
            index.add(image, source, name)
        exact[key].add(source)
        if len(records) % 500 == 0:
            print(f"Audited {len(records)} images", flush=True)

    with (args.output / "records.jsonl").open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, sort_keys=True) + "\n")
    summary = {f"{source}/{label}": dict(counter) for (source, label), counter in sorted(counts.items())}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.output / "quality_summary.json").write_text(json.dumps(quality_summary(records), indent=2) + "\n", encoding="utf-8")
    (args.output / "coverage_estimate.json").write_text(json.dumps(coverage_estimate(records), indent=2) + "\n", encoding="utf-8")
    render_reference_matches(args.output / "reference_matches.jpg", records, args.archives, kaggle)
    for source in ("Autooral", "ODS", "OralTriD"):
        samples = []
        for (pool_source, label), pool in sorted(sample_pools.items()):
            if pool_source == source:
                samples.extend(pool)
        if samples:
            render_sheet(args.output / f"{source.lower()}_overlay_sample.jpg", samples)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
