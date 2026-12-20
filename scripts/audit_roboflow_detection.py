"""Audit Roboflow YOLO detection exports against local annotated sources.

Source images and generated records stay under gitignored data/.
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
import yaml
from PIL import Image, ImageDraw

from audit_roboflow_lesi import CLASSES, Index, SUFFIXES, image_from, reference_images


EXPORTS = {
    "oral_diseases_2": "Oral_Diseases_2.v1.yolov8.zip",
    "hypodontia": "Hypodontia.v1.yolov8.zip",
    "discoloration": "Tooth_Discoloritation.v1.yolov8.zip",
    "dental_dataset": "Dental_Dataset.v1.yolov8.zip",
}
ALIASES = {"calculus": "calculus", "caries": "caries", "gingivitis": "gingivitis",
           "hypodontia": "hypodontia", "hypodotia": "hypodontia",
           "missing tooth": "hypodontia", "missing teeth": "hypodontia",
           "tooth discoloration": "tooth_discoloration", "tooth discolation": "tooth_discoloration",
           "ulcer": "mouth_ulcer", "mouth ulcer": "mouth_ulcer"}


def mapped_name(name):
    normalized = " ".join(str(name).lower().replace("_", " ").replace("-", " ").split())
    return ALIASES.get(normalized, "source:" + normalized)


def parse_boxes(text, class_count):
    """Read YOLO boxes or polygon outlines as normalized bounding boxes."""
    boxes, invalid = [], []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            fields = line.split()
            if len(fields) != 5 and (len(fields) < 7 or len(fields) % 2 != 1):
                raise ValueError
            c = int(fields[0])
            values = list(map(float, fields[1:]))
            if not all(math.isfinite(v) for v in values):
                raise ValueError
            if len(fields) == 5:
                x, y, w, h = values
            else:
                xs, ys = values[::2], values[1::2]
                if len(set(zip(xs, ys))) < 3 or any(not 0 <= v <= 1 for v in values):
                    raise ValueError
                x, y = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
                w, h = max(xs) - min(xs), max(ys) - min(ys)
            if (not 0 <= c < class_count or w <= 0 or h <= 0
                    or x - w / 2 < -0.0001 or y - h / 2 < -0.0001
                    or x + w / 2 > 1.0001 or y + h / 2 > 1.0001):
                raise ValueError
            left, top = max(0, x - w / 2), max(0, y - h / 2)
            right, bottom = min(1, x + w / 2), min(1, y + h / 2)
            if right <= left or bottom <= top:
                raise ValueError
            x, y, w, h = (left + right) / 2, (top + bottom) / 2, right - left, bottom - top
            boxes.append((c, x, y, w, h))
        except (ValueError, OverflowError):
            invalid.append(number)
    return boxes, invalid


def group_rows(rows):
    parent = {r["image"]: r["image"] for r in rows}

    def root(name):
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    hashes = {}
    for row in rows:
        name, digest = row["image"], row["sha256"]
        if digest in hashes:
            parent[root(name)] = root(hashes[digest])
        else:
            hashes[digest] = name
        for other in row["internal_matches"]:
            if other in parent:
                parent[root(name)] = root(other)
    groups = collections.defaultdict(list)
    for row in rows:
        groups[root(row["image"])].append(row)
    return list(groups.values())


def add_references(stack, root):
    readers, entries = reference_images(stack)
    classes = collections.defaultdict(set)
    lesi_rows = map(json.loads, (root / "lesi_v2_audit/records.jsonl").read_text(encoding="utf-8").splitlines())
    lesi_map = {"Calculus": "calculus", "Caries": "caries", "Gingivitis": "gingivitis", "Ulcer": "mouth_ulcer"}
    for row in lesi_rows:
        classes["lesi", row["image"]].update(lesi_map[CLASSES[c]] for c in row["classes"] if CLASSES[c] in lesi_map)
    archive = stack.enter_context(zipfile.ZipFile(root / EXPORTS.get("lesi", "Lesi_Intraoral.v2i.yolov8.zip")))
    readers["lesi"] = archive.read
    entries.extend(("lesi", n) for n in sorted(archive.namelist())
                   if "/images/" in n and PurePosixPath(n).suffix.lower() in SUFFIXES)
    kaggle_root = Path("data/external/kaggle_oral_diseases_annotated_v3")
    for row in map(json.loads, (kaggle_root / "manifest.jsonl").read_text(encoding="utf-8").splitlines()):
        ids = {int(line.split()[0]) for line in (kaggle_root / row["label"]).read_text().splitlines() if line.strip()}
        classes["kaggle", row["image"]].update(("caries", "mouth_ulcer", "tooth_discoloration", "gingivitis")[i]
                                                for i in ids if 0 <= i < 4)
    audit = Path("data/external/research_candidates/audit/records.jsonl")
    for row in map(json.loads, audit.read_text(encoding="utf-8").splitlines()):
        if not row["nonempty"]:
            continue
        target = {("ODS", "Calculus"): "calculus", ("ODS", "Caries"): "caries",
                  ("OralTriD", "OBU"): "mouth_ulcer"}.get((row["source"], (row["labels"] or [""])[0]))
        if row["source"] == "Autooral" and "aphthous" in " ".join(row["labels"]).lower():
            target = "mouth_ulcer"
        if target:
            classes[row["source"].lower(), row["image"]].add(target)
    for row in map(json.loads, Path("data/external/research_candidates/balance/gingivitis_records.jsonl")
                   .read_text(encoding="utf-8").splitlines()):
        if row["nonempty"]:
            classes["gingivitisseg", row["image"]].add("gingivitis")
    hibogi = stack.enter_context(zipfile.ZipFile("data/external/hibogi/source_mirror.zip"))
    for split in ("train", "valid", "test"):
        coco = json.loads(hibogi.read(f"{split}/_annotations.coco.json"))
        categories = {c["id"]: c["name"] for c in coco["categories"]}
        positive = {a["image_id"] for a in coco["annotations"] if categories.get(a["category_id"]) in
                    {"D1", "D2", "D3", "D4", "D5", "D6"}}
        for image in coco["images"]:
            if image["id"] in positive:
                classes["hibogi", f"{split}/{image['file_name']}"].add("caries")
    for source, filename, target in (("focused_calculus", "Calculus_Dataset.v1i.yolov8.zip", "calculus"),
                                     ("focused_discoloration", "Tooth_Discoloration_Dataset.v1i.yolov8.zip",
                                      "tooth_discoloration")):
        archive = stack.enter_context(zipfile.ZipFile(root / filename))
        readers[source] = archive.read
        for name in sorted(archive.namelist()):
            if "/images/" in name and PurePosixPath(name).suffix.lower() in SUFFIXES:
                entries.append((source, name))
                label = str(PurePosixPath(name.replace("/images/", "/labels/")).with_suffix(".txt"))
                if archive.read(label).strip():
                    classes[source, name].add(target)
    return readers, entries, classes


def save_samples(archive, samples, output, source):
    for target, items in samples.items():
        sheet = Image.new("RGB", (900, 250 * ((len(items) + 2) // 3)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, (name, boxes, labels) in enumerate(items):
            image = image_from(archive.read(name), (290, 215))
            overlay = ImageDraw.Draw(image)
            for c, x, y, w, h in boxes:
                a, b = (x - w / 2) * image.width, (y - h / 2) * image.height
                d, e = (x + w / 2) * image.width, (y + h / 2) * image.height
                color = (255, 50, 40) if labels[c] == target else (45, 145, 255)
                overlay.rectangle((a, b, d, e), outline=color, width=2)
            x, y = i % 3 * 300, i // 3 * 250
            sheet.paste(image, (x + (300 - image.width) // 2, y))
            draw.text((x + 4, y + 220), str(PurePosixPath(name).stem)[:33], fill="black")
        safe_target = target.replace(":", "_").replace(" ", "_")
        sheet.save(output / f"{source}_{safe_target}_sample.jpg", quality=87)


def sample_exports(root, output, include_broad):
    """Render deterministic class-stratified box samples without indexing references."""
    output.mkdir(parents=True, exist_ok=True)
    for source, filename in EXPORTS.items():
        if source == "dental_dataset" and not include_broad:
            continue
        with zipfile.ZipFile(root / filename) as archive:
            config = yaml.safe_load(archive.read("data.yaml"))
            labels = config["names"]
            if isinstance(labels, dict):
                labels = [labels[i] for i in range(len(labels))]
            mapped = [mapped_name(label) for label in labels]
            samples, seen, rng = collections.defaultdict(list), collections.Counter(), random.Random(42)
            for name in sorted(n for n in archive.namelist()
                               if "/images/" in n and PurePosixPath(n).suffix.lower() in SUFFIXES):
                label = str(PurePosixPath(name.replace("/images/", "/labels/")).with_suffix(".txt"))
                boxes, _ = parse_boxes(archive.read(label).decode("utf-8-sig"), len(labels))
                for target in sorted({mapped[c] for c, *_ in boxes}):
                    seen[target] += 1
                    pool = samples[target]
                    pos = len(pool) if len(pool) < 6 else rng.randrange(seen[target])
                    if pos < 6:
                        item = (name, boxes, mapped)
                        if pos == len(pool):
                            pool.append(item)
                        else:
                            pool[pos] = item
            save_samples(archive, samples, output, source)


def save_match_sheets(root, output, include_broad):
    """Show sampled candidate matches side by side for visual inspection."""
    destination = output / "match_sheets"
    destination.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        readers, _, _ = add_references(stack, root)
        sources = {s: f for s, f in EXPORTS.items() if include_broad or s != "dental_dataset"}
        for source, filename in sources.items():
            readers[source] = stack.enter_context(zipfile.ZipFile(root / filename)).read
        for source in sources:
            pools, counts, rng = collections.defaultdict(list), collections.Counter(), random.Random(42)
            rows = map(json.loads, (output / f"{source}_records.jsonl").read_text(encoding="utf-8").splitlines())
            for row in rows:
                for other_source, other in row["reference_matches"]:
                    counts[other_source] += 1
                    pool = pools[other_source]
                    pos = len(pool) if len(pool) < 3 else rng.randrange(counts[other_source])
                    if pos < 3:
                        item = (row["image"], other)
                        if pos == len(pool):
                            pool.append(item)
                        else:
                            pool[pos] = item
            for other_source, items in pools.items():
                sheet = Image.new("RGB", (820, 250 * len(items)), "white")
                draw = ImageDraw.Draw(sheet)
                for i, (name, other) in enumerate(items):
                    for col, (label, raw) in enumerate(((name, readers[source](name)),
                                                        (other, readers[other_source](other)))):
                        image = image_from(raw, (400, 215))
                        x, y = col * 410, i * 250
                        sheet.paste(image, (x + (410 - image.width) // 2, y))
                        caption = str(PurePosixPath(label).name)[:55].encode("ascii", "replace").decode("ascii")
                        draw.text((x + 4, y + 220), caption, fill="black")
                sheet.save(destination / f"{source}__{other_source}.jpg", quality=87)


def summarize_records(root, output, include_broad):
    """Rebuild aggregate statistics from completed match records."""
    sources = {s: f for s, f in EXPORTS.items() if include_broad or s != "dental_dataset"}
    with ExitStack() as stack:
        _, _, classes = add_references(stack, root)
        records = {s: list(map(json.loads, (output / f"{s}_records.jsonl").read_text(encoding="utf-8")
                              .splitlines())) for s in sources}
        for source, rows in records.items():
            for row in rows:
                classes[source, row["image"]].update(row["classes"])
        summary = {}
        for source, filename in sources.items():
            path, rows = root / filename, records[source]
            issues, instances = collections.Counter(), collections.Counter()
            positives = collections.defaultdict(set)
            with zipfile.ZipFile(path) as archive:
                labels = yaml.safe_load(archive.read("data.yaml"))["names"]
                if isinstance(labels, dict):
                    labels = [labels[i] for i in range(len(labels))]
                mapped = [mapped_name(label) for label in labels]
                names = set(archive.namelist())
                for row in rows:
                    label = str(PurePosixPath(row["image"].replace("/images/", "/labels/")).with_suffix(".txt"))
                    if label not in names:
                        issues["missing_labels"] += 1
                        text = ""
                    else:
                        text = archive.read(label).decode("utf-8-sig")
                    boxes, invalid = parse_boxes(text, len(labels))
                    issues["invalid_lines"] += len(invalid)
                    issues["empty_labels"] += not boxes
                    for line in text.splitlines():
                        if line.strip():
                            issues["box_lines" if len(line.split()) == 5 else "polygon_lines"] += 1
                            if len(line.split()) == 5:
                                try:
                                    _, x, y, w, h = map(float, line.split())
                                    if min(x - w / 2, y - h / 2) < 0 or max(x + w / 2, y + h / 2) > 1:
                                        issues["boundary_rounding_lines"] += 1
                                except ValueError:
                                    pass
                    for c, *_ in boxes:
                        instances[mapped[c]] += 1
                        positives[mapped[c]].add(row["sha256"])
            groups = group_rows(rows)
            per_class = {}
            for target in sorted(positives):
                selected = [g for g in groups if any(target in r["classes"] for r in g)]
                def matched_target(group):
                    return any(target in classes[s, n] for r in group for s, n in r["reference_matches"])
                def matched_reference(group):
                    return any(r["reference_matches"] for r in group)
                per_class[target] = {"positive_hashes": len(positives[target]), "boxes": instances[target],
                                     "candidate_lineages": len(selected),
                                     "no_same_class_reference_match": sum(not matched_target(g) for g in selected),
                                     "train_only_no_same_class_reference_match": sum(
                                         {r["split"] for r in g} == {"train"} and not matched_target(g) for g in selected),
                                     "no_reference_image_match": sum(not matched_reference(g) for g in selected),
                                     "train_only_no_reference_image_match": sum(
                                         {r["split"] for r in g} == {"train"} and not matched_reference(g) for g in selected),
                                     "school_reference_match": sum(any(s == "school" for r in g
                                         for s, _ in r["reference_matches"]) for g in selected)}
            with path.open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").hexdigest()
            summary[source] = {"sha256": digest, "original_classes": labels,
                               "splits": dict(collections.Counter(r["split"] for r in rows)), "issues": dict(issues),
                               "lineages": len(groups), "cross_split_lineages": sum(
                                   len({r["split"] for r in g}) > 1 for g in groups), "classes": per_class}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/external/roboflow"))
    parser.add_argument("--output", type=Path, default=Path("data/external/roboflow/detection_audit"))
    parser.add_argument("--include-broad", action="store_true")
    parser.add_argument("--samples-only", action="store_true", help="Render sample sheets without matching")
    parser.add_argument("--summarize-only", action="store_true", help="Summarize completed match records")
    parser.add_argument("--match-sheets-only", action="store_true", help="Render sampled candidate match pairs")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.samples_only:
        sample_exports(args.root, args.output, args.include_broad)
        return
    if args.summarize_only:
        summarize_records(args.root, args.output, args.include_broad)
        return
    if args.match_sheets_only:
        save_match_sheets(args.root, args.output, args.include_broad)
        return
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    sift, matcher = cv2.SIFT_create(nfeatures=1000), cv2.BFMatcher(cv2.NORM_L2)
    index, summary = Index(), {}
    with ExitStack() as stack:
        readers, entries, classes = add_references(stack, args.root)
        print(f"Indexing {len(entries)} references", flush=True)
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

        @lru_cache(maxsize=1024)
        def thumbnail(source, name, transform=None):
            image = image_from(readers[source](name), (160, 160))
            if transform is not None:
                image = image.transpose(transform)
            pixels = np.asarray(image.convert("L").resize((96, 96), Image.Resampling.LANCZOS), dtype=np.float32)
            pixels -= pixels.mean()
            scale = np.sqrt(np.mean(pixels * pixels))
            return pixels / max(float(scale), 1e-6)

        def strong_match(source, name, other_source, other, transform):
            a_small = thumbnail(source, name, transform)
            b_small = thumbnail(other_source, other)
            if float(np.mean(a_small * b_small)) >= 0.97:
                return True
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

        for source, filename in EXPORTS.items():
            if source == "dental_dataset" and not args.include_broad:
                continue
            path = args.root / filename
            archive = stack.enter_context(zipfile.ZipFile(path))
            readers[source] = archive.read
            names = set(archive.namelist())
            config = yaml.safe_load(archive.read("data.yaml"))
            labels = config["names"]
            if isinstance(labels, dict):
                labels = [labels[i] for i in range(len(labels))]
            mapped = [mapped_name(label) for label in labels]
            images = sorted(n for n in names if "/images/" in n and PurePosixPath(n).suffix.lower() in SUFFIXES)
            rows, splits, instances = [], collections.Counter(), collections.Counter()
            positives, samples = collections.defaultdict(set), collections.defaultdict(list)
            seen, issues = collections.Counter(), collections.Counter()
            rng = random.Random(42)
            print(f"Auditing {source}: {len(images)} images", flush=True)
            box_archive = stack.enter_context(zipfile.ZipFile(args.output / f"{source}_boxes.zip", "w", zipfile.ZIP_DEFLATED))
            box_archive.writestr("data.yaml", yaml.safe_dump({"train": "train/images", "val": "valid/images",
                                                              "test": "test/images", "names": labels}, sort_keys=False))
            for i, name in enumerate(images):
                split = name.split("/")[0]
                splits[split] += 1
                label = str(PurePosixPath(name.replace("/images/", "/labels/")).with_suffix(".txt"))
                if label not in names:
                    issues["missing_labels"] += 1
                    boxes, invalid = [], []
                else:
                    text = archive.read(label).decode("utf-8-sig")
                    boxes, invalid = parse_boxes(text, len(labels))
                    for line in text.splitlines():
                        if line.strip():
                            issues["box_lines" if len(line.split()) == 5 else "polygon_lines"] += 1
                            if len(line.split()) == 5:
                                try:
                                    _, x, y, w, h = map(float, line.split())
                                    if min(x - w / 2, y - h / 2) < 0 or max(x + w / 2, y + h / 2) > 1:
                                        issues["boundary_rounding_lines"] += 1
                                except ValueError:
                                    pass
                box_archive.writestr(label, "\n".join(f"{c} {x:.8f} {y:.8f} {w:.8f} {h:.8f}"
                                     for c, x, y, w, h in boxes) + ("\n" if boxes else ""))
                issues["invalid_lines"] += len(invalid)
                issues["empty_labels"] += not boxes
                raw = archive.read(name)
                digest = hashlib.sha256(raw).hexdigest()
                targets = {mapped[c] for c, *_ in boxes}
                classes[source, name].update(targets)
                for c, *_ in boxes:
                    instances[mapped[c]] += 1
                for target in sorted(targets):
                    positives[target].add(digest)
                    seen[target] += 1
                    pool = samples[target]
                    pos = len(pool) if len(pool) < 6 else rng.randrange(seen[target])
                    if pos < 6:
                        item = (name, boxes, mapped)
                        if pos == len(pool):
                            pool.append(item)
                        else:
                            pool[pos] = item
                exact = list(index.exact.get(digest, ()))
                matched = list(exact)
                checked = collections.Counter()
                covered = collections.defaultdict(set)
                exact_sources = {s for s, _ in exact}
                candidates = index.candidates(raw)
                candidates.sort(key=lambda c: (not bool(targets & classes[c[1], c[2]]), c[0], c[1], c[2]))
                for _, other_source, other, transform in candidates:
                    if other_source in exact_sources or checked[other_source] >= 3:
                        continue
                    if targets and targets.issubset(covered[other_source]):
                        continue
                    checked[other_source] += 1
                    if strong_match(source, name, other_source, other, transform):
                        matched.append((other_source, other))
                        covered[other_source].update(classes[other_source, other])
                rows.append({"image": name, "split": split, "sha256": digest, "classes": sorted(targets),
                             "invalid_lines": invalid, "internal_matches": [n for s, n in matched if s == source],
                             "reference_matches": [(s, n) for s, n in matched if s != source]})
                index.add(source, name, raw)
                if (i + 1) % 1000 == 0:
                    print(f"{source}: {i + 1}/{len(images)}", flush=True)
            box_archive.close()
            groups = group_rows(rows)
            per_class = {}
            for target in sorted(positives):
                selected = [g for g in groups if any(target in r["classes"] for r in g)]
                def matched_target(group):
                    return any(target in classes[s, n] for r in group for s, n in r["reference_matches"])
                per_class[target] = {"positive_hashes": len(positives[target]), "boxes": instances[target],
                                     "candidate_lineages": len(selected),
                                     "no_same_class_reference_match": sum(not matched_target(g) for g in selected),
                                     "train_only_no_same_class_reference_match": sum(
                                         {r["split"] for r in g} == {"train"} and not matched_target(g) for g in selected)}
            summary[source] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "original_classes": labels,
                               "splits": dict(splits), "issues": dict(issues), "lineages": len(groups),
                               "cross_split_lineages": sum(len({r["split"] for r in g}) > 1 for g in groups),
                               "classes": per_class}
            (args.output / f"{source}_records.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            save_samples(archive, samples, args.output, source)
            (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
