"""Audit Lesi YOLO segmentation and derive a labels-only YOLO detection ZIP.

Run with the ML environment. Outputs stay under data/ by default.
"""

import argparse
import collections
import hashlib
import io
import json
import math
import random
import zipfile
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

CLASSES = ("Calculus", "Caries", "Erythroplakia", "Gingivitis", "Leukoplakia", "Ulcer")
SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
TRANSFORMS = (None, Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM,
              Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180,
              Image.Transpose.ROTATE_270, Image.Transpose.TRANSPOSE, Image.Transpose.TRANSVERSE)
BANDS = ((0, 10), (10, 11), (21, 11), (32, 10), (42, 11), (53, 11))


def parse_polygons(text, class_count=len(CLASSES)):
    """Return valid (class ID, points) and invalid line numbers."""
    polygons, invalid = [], []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            fields = line.split()
            category = int(fields[0])
            values = [float(value) for value in fields[1:]]
            if (not 0 <= category < class_count or len(values) < 6 or len(values) % 2
                    or any(not math.isfinite(v) or not 0 <= v <= 1 for v in values)):
                raise ValueError
            points = list(zip(values[::2], values[1::2]))
            if len(set(points)) < 3 or len({x for x, _ in points}) < 2 or len({y for _, y in points}) < 2:
                raise ValueError
            polygons.append((category, points))
        except (ValueError, IndexError):
            invalid.append(number)
    return polygons, invalid


def box_line(category, points):
    xs, ys = zip(*points)
    return f"{category} {(min(xs) + max(xs)) / 2:.8f} {(min(ys) + max(ys)) / 2:.8f} {max(xs) - min(xs):.8f} {max(ys) - min(ys):.8f}"


def image_from(raw, size):
    with Image.open(io.BytesIO(raw)) as image:
        image.draft("RGB", size)
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail(size, Image.Resampling.LANCZOS)
        return image.copy()


def dhash(image):
    pixels = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    return int.from_bytes(np.packbits(pixels[:, :-1] > pixels[:, 1:]).tobytes(), "big")


class Index:
    def __init__(self):
        self.exact = collections.defaultdict(list)
        self.bands = collections.defaultdict(list)

    def add(self, source, name, raw):
        key = hashlib.sha256(raw).hexdigest()
        value = dhash(image_from(raw, (160, 160)))
        self.exact[key].append((source, name))
        for band, (shift, width) in enumerate(BANDS):
            self.bands[band, (value >> shift) & ((1 << width) - 1)].append((value, source, name))
        return key

    def candidates(self, raw):
        image = image_from(raw, (160, 160))
        matches = {}
        for transform in TRANSFORMS:
            value = dhash(image if transform is None else image.transpose(transform))
            for band, (shift, width) in enumerate(BANDS):
                for other, source, name in self.bands.get((band, (value >> shift) & ((1 << width) - 1)), ()):
                    distance = (value ^ other).bit_count()
                    if distance <= 5 and (source, name) not in matches:
                        matches[source, name] = (distance, transform)
                    elif distance <= 5 and distance < matches[source, name][0]:
                        matches[source, name] = (distance, transform)
        return sorted((distance, source, name, transform) for (source, name), (distance, transform)
                      in matches.items())


def reference_images(stack):
    paths = {
        "school": "data/dataset.zip", "hibogi": "data/external/hibogi/source_mirror.zip",
        "ods": "data/external/research_candidates/ODS_dataset.zip",
        "autooral": "data/external/research_candidates/Autooral.zip",
        "oraltrid": "data/external/research_candidates/OralTriD.zip",
        "gingivitisseg": "data/external/research_candidates/GingivitisSeg.zip",
    }
    readers, entries = {}, []
    for source, path in paths.items():
        if not Path(path).exists():
            continue
        archive = stack.enter_context(zipfile.ZipFile(path))
        readers[source] = archive.read
        for name in sorted(archive.namelist()):
            if PurePosixPath(name).suffix.lower() not in SUFFIXES:
                continue
            if source == "ods" and "/img/" not in name:
                continue
            if source == "autooral" and "/data_" not in name:
                continue
            if source == "oraltrid" and "/Images/" not in name:
                continue
            if source == "gingivitisseg" and "/img_dir/" not in name:
                continue
            entries.append((source, name))
    base = Path("data/external/kaggle_oral_diseases_annotated_v3")
    manifest = base / "manifest.jsonl"
    if manifest.exists():
        readers["kaggle"] = lambda name: (base / name).read_bytes()
        entries.extend(("kaggle", name) for name in sorted({json.loads(line)["image"]
                       for line in manifest.read_text(encoding="utf-8").splitlines()}))
    return readers, entries


def summarize_lineages(records):
    """Group exact and strong candidate copies, including links across splits."""
    parent = {row["image"]: row["image"] for row in records}

    def root(name):
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    hashes = {}
    for row in records:
        name, key = row["image"], row["sha256"]
        if key in hashes:
            parent[root(name)] = root(hashes[key])
        else:
            hashes[key] = name
        for source, other in row["exact_matches"] + row["strong_candidates"]:
            if source == "lesi" and other in parent:
                parent[root(name)] = root(other)

    groups = collections.defaultdict(list)
    for row in records:
        groups[root(row["image"])].append(row)
    totals = collections.defaultdict(collections.Counter)
    crossing = 0
    for group in groups.values():
        splits = {row["split"] for row in group}
        crossing += len(splits) > 1
        categories = {category for row in group for category in row["classes"]}
        sources = {source for row in group for source, _ in row["exact_matches"] + row["strong_candidates"]
                   if source != "lesi"}
        for category in categories:
            count = totals[CLASSES[category]]
            count["lineages"] += 1
            count["cross_split"] += len(splits) > 1
            count["train_only"] += splits == {"train"}
            count["no_reference_match"] += not sources
            count["no_annotated_reference_match"] += not (sources - {"school"})
            count["train_only_no_reference_match"] += splits == {"train"} and not sources
            count["train_only_no_annotated_reference_match"] += splits == {"train"} and not (sources - {"school"})
            for source in sources:
                count[f"matched_{source}"] += 1
    return {"candidate_lineages": len(groups), "cross_split_lineages": crossing,
            "classes": {name: dict(totals[name]) for name in CLASSES}}


def save_match_sheets(records, archive_path, output):
    """Render a deterministic sample of geometrically matched image pairs."""
    pairs = collections.defaultdict(list)
    for row in records:
        for source, other in row["strong_candidates"]:
            pairs[source].append((row["image"], other))
    rng = random.Random(42)
    selected = [(source, a, b) for source, items in sorted(pairs.items())
                for a, b in rng.sample(items, min(3, len(items)))]
    with ExitStack() as stack:
        readers, _ = reference_images(stack)
        readers["lesi"] = stack.enter_context(zipfile.ZipFile(archive_path)).read
        for page in range(0, len(selected), 6):
            sheet = Image.new("RGB", (800, 235 * len(selected[page:page + 6])), "white")
            draw = ImageDraw.Draw(sheet)
            for i, (source, a, b) in enumerate(selected[page:page + 6]):
                for column, raw in enumerate((readers["lesi"](a), readers[source](b))):
                    image = image_from(raw, (390, 205))
                    sheet.paste(image, (column * 400 + (400 - image.width) // 2, i * 235))
                draw.text((5, i * 235 + 208), f"Lesi / {source}  {PurePosixPath(a).stem[:22]}", fill="black")
            sheet.save(output / f"matches_{page // 6:02}.jpg", quality=88)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/external/roboflow/Lesi_Intraoral.v2i.yolov8.zip"))
    parser.add_argument("--output", type=Path, default=Path("data/external/roboflow/lesi_v2_audit"))
    parser.add_argument("--summarize-only", action="store_true", help="Summarize an existing records.jsonl")
    parser.add_argument("--match-sheets-only", action="store_true", help="Render sampled strong matches from existing records")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.match_sheets_only:
        records = [json.loads(line) for line in (args.output / "records.jsonl").read_text(encoding="utf-8").splitlines()]
        save_match_sheets(records, args.archive, args.output)
        return
    if args.summarize_only:
        records = [json.loads(line) for line in (args.output / "records.jsonl").read_text(encoding="utf-8").splitlines()]
        result = summarize_lineages(records)
        (args.output / "lineages.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
        return
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    sift, matcher = cv2.SIFT_create(nfeatures=1000), cv2.BFMatcher(cv2.NORM_L2)
    index = Index()
    counts, splits, issues = collections.Counter(), collections.Counter(), collections.Counter()
    positive = collections.defaultdict(set)
    novel = collections.defaultdict(set)
    instances = collections.Counter()
    records, samples = [], collections.defaultdict(list)
    rng = random.Random(42)

    with ExitStack() as stack:
        readers, entries = reference_images(stack)
        print(f"Indexing {len(entries)} reference images", flush=True)
        for source, name in entries:
            index.add(source, name, readers[source](name))
        archive = stack.enter_context(zipfile.ZipFile(args.archive))
        readers["lesi"] = archive.read
        names = set(archive.namelist())

        @lru_cache(maxsize=256)
        def features(source, name, transform=None):
            image = image_from(readers[source](name), (512, 512))
            if transform is not None:
                image = image.transpose(transform)
            gray = np.asarray(image.convert("L"))
            points, descriptors = sift.detectAndCompute(gray, None)
            return points, descriptors, gray.shape

        def strong_match(name, source, other, transform):
            a, da, sa = features("lesi", name, transform)
            b, db, sb = features(source, other)
            if da is None or db is None or len(db) < 2:
                return False
            matches = [m for pair in matcher.knnMatch(da, db, k=2) if len(pair) == 2
                       for m, n in [pair] if m.distance < 0.75 * n.distance]
            if len(matches) < 20:
                return False
            pa = np.float32([a[m.queryIdx].pt for m in matches])
            pb = np.float32([b[m.trainIdx].pt for m in matches])
            _, mask = cv2.findHomography(pa, pb, cv2.RANSAC, 4.0)
            if mask is None:
                return False
            keep = mask.ravel().astype(bool)
            def coverage(points, shape):
                return cv2.contourArea(cv2.convexHull(points)) / (shape[0] * shape[1]) if len(points) >= 3 else 0
            return (keep.sum() >= 20 and keep.sum() >= 0.35 * len(matches)
                    and min(coverage(pa[keep], sa), coverage(pb[keep], sb)) >= 0.02)

        image_names = sorted(n for n in names if "/images/" in n and PurePosixPath(n).suffix.lower() in SUFFIXES)
        with zipfile.ZipFile(args.output / "detection_labels.zip", "w", zipfile.ZIP_DEFLATED) as boxes:
            boxes.writestr("data.yaml", "train: train/images\nval: valid/images\ntest: test/images\nnames: " + json.dumps(CLASSES) + "\n")
            for name in image_names:
                split = name.split("/")[0]
                splits[split] += 1
                label = str(PurePosixPath(name.replace("/images/", "/labels/")).with_suffix(".txt"))
                if label not in names:
                    issues["missing_label"] += 1
                    continue
                polygons, invalid = parse_polygons(archive.read(label).decode("utf-8-sig"))
                issues["invalid_lines"] += len(invalid)
                if invalid:
                    issues["images_with_invalid_lines"] += 1
                raw = archive.read(name)
                key = hashlib.sha256(raw).hexdigest()
                exact = list(index.exact.get(key, ()))
                candidates = index.candidates(raw) if not exact else []
                strong = []
                checked = collections.Counter()
                for _, source, other, transform in candidates:
                    if checked[source] >= 3:
                        continue
                    checked[source] += 1
                    if strong_match(name, source, other, transform):
                        strong.append((source, other))
                external = any(source != "lesi" for source, _ in exact + strong)
                internal = any(source == "lesi" for source, _ in exact + strong)
                labels = {category for category, _ in polygons}
                if not polygons:
                    issues["empty_or_invalid_labels"] += 1
                if external:
                    counts["external_match_images"] += 1
                if internal:
                    counts["internal_match_images"] += 1
                for category in labels:
                    positive[category].add(key)
                    if not external and not internal and not invalid:
                        novel[category].add(key)
                for category, _ in polygons:
                    instances[category] += 1
                boxes.writestr(label, "\n".join(box_line(c, p) for c, p in polygons) + ("\n" if polygons else ""))
                record = {"image": name, "sha256": key, "split": split, "classes": sorted(labels),
                          "invalid_lines": invalid, "exact_matches": exact, "strong_candidates": strong}
                records.append(record)
                for category in labels:
                    pool = samples[category]
                    counts[f"sample_seen_{category}"] += 1
                    position = len(pool) if len(pool) < 6 else rng.randrange(counts[f"sample_seen_{category}"])
                    if position < 6:
                        item = (name, polygons)
                        if position == len(pool):
                            pool.append(item)
                        else:
                            pool[position] = item
                if not exact and not internal:
                    index.add("lesi", name, raw)

        colors = ((255, 70, 70), (70, 220, 70), (90, 160, 255), (255, 180, 40), (220, 90, 220), (40, 220, 220))
        for category, pool in samples.items():
            sheet = Image.new("RGB", (900, 250 * ((len(pool) + 2) // 3)), "white")
            draw = ImageDraw.Draw(sheet)
            for i, (name, polygons) in enumerate(pool):
                with Image.open(io.BytesIO(archive.read(name))) as original:
                    image = ImageOps.exif_transpose(original).convert("RGB")
                image.thumbnail((295, 220))
                overlay = ImageDraw.Draw(image, "RGBA")
                for c, points in polygons:
                    xy = [(x * image.width, y * image.height) for x, y in points]
                    overlay.polygon(xy, fill=(*colors[c], 55), outline=(*colors[c], 255), width=2)
                x, y = i % 3 * 300, i // 3 * 250
                sheet.paste(image, (x + (300 - image.width) // 2, y))
                draw.text((x + 4, y + 225), f"{CLASSES[category]} {PurePosixPath(name).stem[:25]}", fill="black")
            sheet.save(args.output / f"sample_{category}.jpg", quality=87)

    summary = {"archive_sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
               "reference_sources": sorted(readers.keys() - {"lesi"}), "splits": dict(splits),
               "issues": dict(issues), "matches": {k: v for k, v in counts.items() if "match" in k},
               "classes": {name: {"unique_positive_hashes": len(positive[i]), "instances": instances[i],
                                  "unmatched_positive_hashes": len(novel[i])} for i, name in enumerate(CLASSES)}}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (args.output / "records.jsonl").open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record) + "\n")
    (args.output / "lineages.json").write_text(json.dumps(summarize_lineages(records), indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
