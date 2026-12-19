"""Audit the two focused Roboflow segmentation exports and derive YOLO boxes.

Run with the ML environment after downloading the pinned v1 archives.
"""

import argparse
import collections
import hashlib
import io
import json
import random
import zipfile
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
from PIL import Image, ImageDraw

from audit_roboflow_lesi import Index, SUFFIXES, box_line, image_from, parse_polygons, reference_images
from audit_annotated_dental_sources import mask_present


ARCHIVES = {
    "calculus": ("Calculus_Dataset.v1i.yolov8.zip", "calculus"),
    "discoloration": ("Tooth_Discoloration_Dataset.v1i.yolov8.zip", "tooth-discoloration"),
}


def group_rows(rows):
    """Group source filename variants and strong visual matches within a source."""
    parent = {row["image"]: row["image"] for row in rows}

    def root(name):
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    by_name, by_hash = {}, {}
    for row in rows:
        name = row["image"]
        for table, key in ((by_name, row["source_stem"]), (by_hash, row["sha256"])):
            if key in table:
                parent[root(name)] = root(table[key])
            else:
                table[key] = name
        for other in row["internal_matches"]:
            if other in parent:
                parent[root(name)] = root(other)
    groups = collections.defaultdict(list)
    for row in rows:
        groups[root(row["image"])].append(row)
    return list(groups.values())


def summarize_same_class(root, output):
    """Estimate novel spatial supervision using the matched source annotations."""
    lesi = {r["image"]: r["classes"] for r in map(json.loads,
            (root / "lesi_v2_audit/records.jsonl").read_text(encoding="utf-8").splitlines())}
    kaggle_root = Path("data/external/kaggle_oral_diseases_annotated_v3")
    kaggle = {r["image"]: {int(line.split()[0]) for line in (kaggle_root / r["label"]).read_text().splitlines()
                          if line.strip()} for r in map(json.loads,
              (kaggle_root / "manifest.jsonl").read_text(encoding="utf-8").splitlines())}
    with zipfile.ZipFile("data/external/research_candidates/ODS_dataset.zip") as ods:
        def same_class(target, source, name):
            if source == "lesi":
                return target == "calculus" and 0 in lesi.get(name, ())
            if source == "kaggle":
                return target == "discoloration" and 2 in kaggle.get(name, ())
            if source == "ods" and target == "calculus" and "/Calculus/img/" in name:
                stem = str(PurePosixPath(name.replace("/img/", "/label/")).with_suffix(""))
                masks = [stem + ext for ext in (".png", ".jpg") if stem + ext in ods.namelist()]
                if len(masks) == 1:
                    with Image.open(io.BytesIO(ods.read(masks[0]))) as mask:
                        return mask_present(mask)
            return False

        result = {}
        for target in ARCHIVES:
            rows = list(map(json.loads, (output / f"{target}_records.jsonl").read_text(encoding="utf-8").splitlines()))
            groups = group_rows(rows)
            matched = [any(same_class(target, source, name) for row in group
                           for source, name in row["reference_matches"]) for group in groups]
            result[target] = {"same_class_spatial_match": sum(matched),
                              "no_same_class_spatial_match": len(groups) - sum(matched),
                              "train_only_no_same_class_spatial_match": sum(
                                  not match and {r["split"] for r in group} == {"train"}
                                  for group, match in zip(groups, matched))}
    (output / "same_class_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


def save_match_sheets(root, output):
    """Render a small deterministic sample of cross-source candidate matches."""
    with ExitStack() as stack:
        readers, _ = reference_images(stack)
        for source, filename in [("lesi", "Lesi_Intraoral.v2i.yolov8.zip")] + [
                (key, value[0]) for key, value in ARCHIVES.items()]:
            readers[source] = stack.enter_context(zipfile.ZipFile(root / filename)).read
        pairs = []
        for source in ARCHIVES:
            rows = map(json.loads, (output / f"{source}_records.jsonl").read_text(encoding="utf-8").splitlines())
            by_reference = collections.defaultdict(list)
            for row in rows:
                for other_source, other in row["reference_matches"]:
                    by_reference[other_source].append((row["image"], other))
            for other_source, matches in sorted(by_reference.items()):
                pairs.extend((source, name, other_source, other) for name, other in
                             random.Random(42).sample(matches, min(2, len(matches))))
        for start in range(0, len(pairs), 6):
            sheet = Image.new("RGB", (800, 235 * len(pairs[start:start + 6])), "white")
            draw = ImageDraw.Draw(sheet)
            for i, (source, name, other_source, other) in enumerate(pairs[start:start + 6]):
                for col, raw in enumerate((readers[source](name), readers[other_source](other))):
                    image = image_from(raw, (390, 205))
                    sheet.paste(image, (col * 400 + (400 - image.width) // 2, i * 235))
                draw.text((5, i * 235 + 208), f"{source} / {other_source}", fill="black")
            sheet.save(output / f"focused_matches_{start // 6:02}.jpg", quality=88)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/external/roboflow"))
    parser.add_argument("--output", type=Path, default=Path("data/external/roboflow/focused_audit"))
    parser.add_argument("--summarize-only", action="store_true", help="Compare existing records to source class labels")
    parser.add_argument("--match-sheets-only", action="store_true", help="Render sampled cross-source matches")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        summarize_same_class(args.root, args.output)
        return
    if args.match_sheets_only:
        save_match_sheets(args.root, args.output)
        return
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    sift, matcher = cv2.SIFT_create(nfeatures=1000), cv2.BFMatcher(cv2.NORM_L2)
    index = Index()
    summary = {}

    with ExitStack() as stack:
        readers, entries = reference_images(stack)
        lesi = stack.enter_context(zipfile.ZipFile(args.root / "Lesi_Intraoral.v2i.yolov8.zip"))
        readers["lesi"] = lesi.read
        entries.extend(("lesi", name) for name in sorted(lesi.namelist())
                       if "/images/" in name and PurePosixPath(name).suffix.lower() in SUFFIXES)
        print(f"Indexing {len(entries)} reference images", flush=True)
        for source, name in entries:
            index.add(source, name, readers[source](name))

        @lru_cache(maxsize=256)
        def features(source, name, transform=None):
            image = image_from(readers[source](name), (512, 512))
            if transform is not None:
                image = image.transpose(transform)
            gray = np.asarray(image.convert("L"))
            points, descriptors = sift.detectAndCompute(gray, None)
            return points, descriptors, gray.shape

        def strong_match(source, name, other_source, other, transform):
            a, da, sa = features(source, name, transform)
            b, db, sb = features(other_source, other)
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

        for source, (filename, class_name) in ARCHIVES.items():
            path = args.root / filename
            archive = stack.enter_context(zipfile.ZipFile(path))
            readers[source] = archive.read
            names = set(archive.namelist())
            images = sorted(n for n in names if "/images/" in n and PurePosixPath(n).suffix.lower() in SUFFIXES)
            rows, splits = [], collections.Counter()
            instances = invalid_count = missing = empty = 0
            with zipfile.ZipFile(args.output / f"{source}_detection_labels.zip", "w", zipfile.ZIP_DEFLATED) as boxes:
                boxes.writestr("data.yaml", "train: train/images\nval: valid/images\ntest: test/images\nnames: "
                               + json.dumps([class_name]) + "\n")
                for name in images:
                    split = name.split("/")[0]
                    splits[split] += 1
                    label = str(PurePosixPath(name.replace("/images/", "/labels/")).with_suffix(".txt"))
                    if label not in names:
                        missing += 1
                        continue
                    polygons, invalid = parse_polygons(archive.read(label).decode("utf-8-sig"), 1)
                    invalid_count += len(invalid)
                    empty += not polygons
                    instances += len(polygons)
                    boxes.writestr(label, "\n".join(box_line(c, p) for c, p in polygons) + ("\n" if polygons else ""))
                    raw = archive.read(name)
                    digest = hashlib.sha256(raw).hexdigest()
                    stem = PurePosixPath(name).stem.split(".rf.")[0]
                    exact = list(index.exact.get(digest, ()))
                    strong = []
                    checked = collections.Counter()
                    for _, other_source, other, transform in (index.candidates(raw) if not exact else []):
                        if other_source == source and PurePosixPath(other).stem.split(".rf.")[0] == stem:
                            continue
                        if checked[other_source] >= 3:
                            continue
                        checked[other_source] += 1
                        if strong_match(source, name, other_source, other, transform):
                            strong.append((other_source, other))
                    matches = exact + strong
                    rows.append({"image": name, "split": split, "source_stem": stem, "sha256": digest,
                                 "instances": len(polygons), "invalid_lines": invalid,
                                 "internal_matches": [n for s, n in matches if s == source],
                                 "reference_matches": [(s, n) for s, n in matches if s != source]})
                    index.add(source, name, raw)

            groups = group_rows(rows)
            summary[source] = {"archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                               "splits": dict(splits), "instances": instances, "invalid_lines": invalid_count,
                               "missing_labels": missing, "empty_labels": empty,
                               "unique_hashes": len({r["sha256"] for r in rows}),
                               "candidate_lineages": len(groups),
                               "cross_split_lineages": sum(len({r["split"] for r in g}) > 1 for g in groups),
                               "no_reference_match": sum(not any(r["reference_matches"] for r in g) for g in groups),
                               "train_only_no_reference_match": sum(
                                   {r["split"] for r in g} == {"train"} and not any(r["reference_matches"] for r in g)
                                   for g in groups)}
            (args.output / f"{source}_records.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            sheet = Image.new("RGB", (900, 750), "white")
            draw = ImageDraw.Draw(sheet)
            sample = random.Random(42).sample(rows, min(9, len(rows)))
            for i, row in enumerate(sample):
                image = image_from(archive.read(row["image"]), (290, 215))
                label = str(PurePosixPath(row["image"].replace("/images/", "/labels/")).with_suffix(".txt"))
                polygons, _ = parse_polygons(archive.read(label).decode("utf-8-sig"), 1)
                overlay = ImageDraw.Draw(image, "RGBA")
                for _, points in polygons:
                    overlay.polygon([(x * image.width, y * image.height) for x, y in points],
                                    fill=(255, 60, 60, 55), outline=(255, 60, 60, 255), width=2)
                x, y = i % 3 * 300, i // 3 * 250
                sheet.paste(image, (x + (300 - image.width) // 2, y))
                draw.text((x + 4, y + 220), row["source_stem"][:35], fill="black")
            sheet.save(args.output / f"{source}_sample.jpg", quality=88)

    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    summarize_same_class(args.root, args.output)


if __name__ == "__main__":
    main()
