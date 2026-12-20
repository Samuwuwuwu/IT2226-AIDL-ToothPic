"""Count unique positive spatial annotations separately from school folder labels.

Run after audit_annotated_dental_sources.py. All generated outputs stay under data/.
"""

import argparse
import collections
import io
import json
import random
import zipfile
from pathlib import Path, PurePosixPath

from PIL import Image, ImageChops, ImageDraw

from audit_annotated_dental_sources import IMAGE_SUFFIXES, SimilarityIndex, digest, preview


def add_reference(index, exact, source, name, raw):
    key = digest(raw)
    if source not in exact[key]:
        _, image = preview(raw)
        index.add(image, source, name)
    exact[key].add(source)
    return key


def source_counts(sources):
    return {source: {label: len(keys) for label, keys in sorted(labels.items())}
            for source, labels in sorted(sources.items())}


def save_balance_chart(path, counts):
    labels = [("Caries", "caries"), ("Calculus", "calculus"), ("Mouth ulcer", "mouth_ulcer"),
              ("Tooth discoloration", "tooth_discoloration"), ("Hypodontia", "hypodontia"),
              ("Normal", "normal"), ("Gingivitis (additional)", "gingivitis"), ("Plaque (optional)", "plaque")]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="440" viewBox="0 0 760 440">',
           '<rect width="760" height="440" fill="white"/>',
           '<g font-family="Arial,sans-serif" fill="#18212b">',
           '<text x="20" y="28" font-size="20" font-weight="bold">Spatially annotated positive images</text>',
           '<text x="20" y="50" font-size="13">Unique byte hashes across source splits, before patient and near-copy grouping</text>']
    maximum = max(counts.values(), default=1) or 1
    for i, (label, key) in enumerate(labels):
        value = counts.get(key, 0)
        y = 75 + i * 43
        width = 425 * value / maximum
        color = "#168779" if key in ("gingivitis", "plaque") else "#4169a1"
        svg.extend([f'<text x="20" y="{y + 19}" font-size="15">{label}</text>',
                    f'<rect x="200" y="{y}" width="{width:.1f}" height="26" rx="3" fill="{color}"/>',
                    f'<text x="{210 + width:.1f}" y="{y + 19}" font-size="15">{value:,}</text>'])
    svg.append('</g></svg>')
    path.write_text("\n".join(svg) + "\n", encoding="utf-8")


def foreground(mask):
    red, green, blue = mask.convert("RGB").split()
    return ImageChops.lighter(ImageChops.lighter(red, green), blue)


def add_sample(samples, seen, rng, split, name, raw, mask):
    seen[split] += 1
    position = len(samples[split]) if seen[split] <= 6 else rng.randrange(seen[split])
    if position >= 6:
        return
    with Image.open(io.BytesIO(raw)) as original:
        original.thumbnail((270, 190), Image.Resampling.LANCZOS)
        image = original.convert("RGBA")
    alpha = mask.resize(image.size, Image.Resampling.NEAREST).point(lambda p: 120 if p else 0)
    overlay = Image.new("RGBA", image.size, (255, 40, 35, 0))
    overlay.putalpha(alpha)
    sample = (name, Image.alpha_composite(image, overlay).convert("RGB"))
    if position == len(samples[split]):
        samples[split].append(sample)
    else:
        samples[split][position] = sample


def save_samples(path, samples):
    rows = [(split, name, image) for split, pool in sorted(samples.items()) for name, image in pool]
    if not rows:
        return
    width, height, columns = 280, 215, 3
    canvas = Image.new("RGB", (width * columns, height * ((len(rows) + columns - 1) // columns)), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (split, name, image) in enumerate(rows):
        x, y = i % columns * width, i // columns * height
        canvas.paste(image, (x + (width - image.width) // 2, y))
        draw.text((x + 4, y + 193), f"{split}: {PurePosixPath(name).stem[:28]}", fill="black")
    canvas.save(path, quality=88)


def save_match_samples(output, archive, records):
    with zipfile.ZipFile("data/dataset.zip") as school, zipfile.ZipFile("data/external/hibogi/source_mirror.zip") as hibogi:
        readers = {"school": school.read, "hibogi": hibogi.read, "gingivitis": archive.read,
                   "kaggle": lambda name: (Path("data/external/kaggle_oral_diseases_annotated_v3") / name).read_bytes()}
        for source, read in readers.items():
            matches = []
            for row in records:
                match = row["near_internal"] if source == "gingivitis" else row["near_reference"].get(source)
                if match:
                    matches.append((row["image"], match))
            if not matches:
                continue
            chosen = random.Random(42).sample(matches, min(6, len(matches)))
            canvas = Image.new("RGB", (400, 185 * len(chosen)), "white")
            draw = ImageDraw.Draw(canvas)
            for i, (name, (distance, reference)) in enumerate(chosen):
                for column, raw in enumerate((archive.read(name), read(reference))):
                    _, image = preview(raw)
                    canvas.paste(image, (column * 200 + (200 - image.width) // 2, i * 185))
                draw.text((5, i * 185 + 160), f"{source}, d={distance}", fill="black")
            canvas.save(output / f"gingivitis_match_{source}.jpg", quality=88)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gingivitis", type=Path, default=Path("data/external/research_candidates/GingivitisSeg.zip"))
    parser.add_argument("--output", type=Path, default=Path("data/external/research_candidates/balance"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sources = collections.defaultdict(lambda: collections.defaultdict(set))
    school = collections.defaultdict(set)
    exact = collections.defaultdict(set)
    index = SimilarityIndex()

    with zipfile.ZipFile("data/dataset.zip") as archive:
        for name in sorted(archive.namelist()):
            if PurePosixPath(name).suffix.lower() in IMAGE_SUFFIXES:
                key = add_reference(index, exact, "school", name, archive.read(name))
                school[name.split("/")[1].lower()].add(key)

    with zipfile.ZipFile("data/external/hibogi/source_mirror.zip") as archive:
        for name in sorted(archive.namelist()):
            if PurePosixPath(name).suffix.lower() in IMAGE_SUFFIXES:
                add_reference(index, exact, "hibogi", name, archive.read(name))
        for name in sorted(n for n in archive.namelist() if n.endswith("_annotations.coco.json")):
            coco = json.loads(archive.read(name))
            positive = {a["image_id"] for a in coco["annotations"] if a["category_id"] >= 2}
            for image in coco["images"]:
                if image["id"] in positive:
                    raw = archive.read(f"{name.split('/')[0]}/{image['file_name']}")
                    sources["HI BOGI"]["caries"].add(digest(raw))

    kaggle = Path("data/external/kaggle_oral_diseases_annotated_v3")
    names = ("caries", "mouth_ulcer", "tooth_discoloration", "gingivitis")
    groups = collections.defaultdict(list)
    for line in (kaggle / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = add_reference(index, exact, "kaggle", row["image"], (kaggle / row["image"]).read_bytes())
        if key != row["image_sha256"]:
            raise ValueError(f"Hash mismatch: {row['image']}")
        boxes = tuple(sorted(tuple(line.split()) for line in (kaggle / row["label"]).read_text().splitlines() if line.strip()))
        groups[key].append(boxes)
    conflicts = 0
    for key, group in groups.items():
        if len(set(group)) != 1:
            conflicts += 1
            continue
        for box in group[0]:
            sources["Kaggle"][names[int(box[0])]].add(key)

    audit = Path("data/external/research_candidates/audit/records.jsonl")
    groups = collections.defaultdict(list)
    for line in audit.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        groups[row["source"], row["image_sha256"]].append(row)
    mappings = {
        "ODS": {"Calculus": "calculus", "Plaques": "plaque"},
        "Autooral": {label: "mouth_ulcer" for label in (
            "Herpes-like Aphthous Ulcers", "Mild aphthous ulcers", "Severe aphthous ulcers")},
        "OralTriD": {"OBU": "mouth_ulcer"},
    }
    for (source, key), group in groups.items():
        mapping = mappings[source]
        labels = {label for row in group for label in row["labels"]}
        if (len(labels) == 1 and labels <= mapping.keys() and
                all(row["nonempty"] and row["size_matches"] and row["invalid_shapes"] in (None, 0)
                    and not set(row["exact_sources"]) & {"school", "kaggle", "hibogi"} for row in group)):
            sources[source][mapping[next(iter(labels))]].add(key)

    records, samples, seen = [], collections.defaultdict(list), collections.Counter()
    image_splits = {}
    rng = random.Random(42)
    with zipfile.ZipFile(args.gingivitis) as archive:
        entries = sorted(n for n in archive.namelist() if "/img_dir/" in n and PurePosixPath(n).suffix.lower() in IMAGE_SUFFIXES)
        for name in entries:
            annotation = str(PurePosixPath(name.replace("/img_dir/", "/ann_dir/")).with_suffix(".png"))
            raw, mask_raw = archive.read(name), archive.read(annotation)
            key = digest(raw)
            size, image = preview(raw)
            with Image.open(io.BytesIO(mask_raw)) as original:
                mask = foreground(original)
                valid_size = original.size == size
                nonempty = mask.getbbox() is not None
                fraction = sum(mask.histogram()[1:]) / (mask.width * mask.height)
            split = name.split("/img_dir/")[1].split("/")[0]
            near = index.find(image)
            internal = near.pop("gingivitis", None)
            row = {"image": name, "annotation": annotation, "sha256": key, "mask_sha256": digest(mask_raw),
                   "split": split, "size_matches": valid_size, "nonempty": nonempty, "foreground_fraction": fraction,
                   "exact_reference": sorted(exact.get(key, ())), "near_reference": near,
                   "near_internal": internal, "near_internal_cross_split": bool(internal and image_splits[internal[1]] != split)}
            records.append(row)
            index.add(image, "gingivitis", name)
            image_splits[name] = split
            if valid_size and nonempty:
                add_sample(samples, seen, rng, split, name, raw, mask)
            if len(records) % 200 == 0:
                print(f"Checked {len(records)} gingivitis images", flush=True)
        save_match_samples(args.output, archive, records)

    groups = collections.defaultdict(list)
    for row in records:
        groups[row["sha256"]].append(row)
    for key, group in groups.items():
        if all(r["size_matches"] and r["nonempty"] for r in group) and len({r["mask_sha256"] for r in group}) == 1:
            sources["GingivitisSeg"]["gingivitis"].add(key)

    combined = collections.defaultdict(set)
    for labels in sources.values():
        for label, keys in labels.items():
            combined[label].update(keys)
    summary = {
        "school_unique_by_folder": {label: len(keys) for label, keys in sorted(school.items())},
        "spatial_unique_by_source": source_counts(sources),
        "spatial_unique_by_class": {label: len(keys) for label, keys in sorted(combined.items())},
        "kaggle_conflicting_box_groups": conflicts,
        "gingivitis": {
            "images": len(records), "unique_hashes": len(groups),
            "nonempty": sum(r["nonempty"] for r in records),
            "size_mismatches": sum(not r["size_matches"] for r in records),
            "splits": dict(collections.Counter(r["split"] for r in records)),
            "duplicate_groups_crossing_splits": sum(len({r["split"] for r in g}) > 1 for g in groups.values()),
            "near_internal_candidates": sum(r["near_internal"] is not None for r in records),
            "near_internal_cross_split_candidates": sum(r["near_internal_cross_split"] for r in records),
            "foreground_fraction_range": [min(r["foreground_fraction"] for r in records), max(r["foreground_fraction"] for r in records)],
            "exact_reference_matches": dict(collections.Counter(s for r in records for s in r["exact_reference"])),
            "near_reference_candidates": dict(collections.Counter(s for r in records for s in r["near_reference"]
                                                                     if s not in r["exact_reference"])),
        },
    }
    (args.output / "gingivitis_records.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records), encoding="utf-8")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    save_samples(args.output / "gingivitis_overlay_sample.jpg", samples)
    save_balance_chart(args.output / "spatial_class_balance.svg", summary["spatial_unique_by_class"])
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
