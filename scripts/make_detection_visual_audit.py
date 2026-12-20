"""Build local, stratified contact sheets without changing labels or training."""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from aidl_ml.detection import CLASSES
from aidl_ml.detection.cross_source import compare
from aidl_ml.detection.diagnostics import font
from aidl_ml.detection.geometry import area, sheets


def rank(value, seed):
    return hashlib.sha256(f"{seed}:{value}".encode()).digest()


def render(path, boxes, title, subtitle):
    with Image.open(path) as image:
        image = image.convert("RGB")
    thumb = ImageOps.contain(image, (470, 315))
    w, h = thumb.size
    draw = ImageDraw.Draw(thumb)
    for box, color in boxes:
        draw.rectangle(tuple(v * (w if i % 2 == 0 else h) for i, v in enumerate(box)),
                       outline=color, width=3)
    card = Image.new("RGB", (490, 385), "#182332")
    card.paste(thumb, ((490 - w) // 2, (315 - h) // 2))
    draw = ImageDraw.Draw(card)
    draw.text((12, 320), title, font=font(18), fill="white")
    draw.text((12, 348), subtitle, font=font(15), fill="#B9C9DD")
    return card


def source_sample(provenance, seed, per_group):
    groups = defaultdict(lambda: defaultdict(list))
    for ident, row in provenance.items():
        for index, ann in enumerate(row["source_annotations"]):
            groups[ann["source"], ann["target"]][ident].append((index, ann))
    selected, used = [], set()
    for (source, cls), images in sorted(groups.items()):
        candidates = []
        for ident, anns in images.items():
            index, ann = min(anns, key=lambda v: rank(f"{ident}:{v[0]}", seed))
            candidates.append({"id": ident, "index": index, "source": source, "class": cls,
                               "box": ann["box"], "split": provenance[ident]["split"],
                               "original_label": ann["original_label"], "kind": ann["kind"]})
        candidates.sort(key=lambda x: (area(x["box"]), x["id"]))
        for q in range(4):
            bucket = candidates[len(candidates) * q // 4:len(candidates) * (q + 1) // 4]
            bucket.sort(key=lambda x: rank(f'{x["id"]}:{x["index"]}', seed))
            count = 0
            for item in bucket:
                if item["id"] in used:
                    continue
                selected.append(item)
                used.add(item["id"])
                count += 1
                if count == per_group // 4:
                    break
    return selected


def shared_sample(registry, ids, seed, per_class):
    _, examples, _ = compare(registry, ids)
    candidates = defaultdict(list)
    for (a, b, cls), rows in examples.items():
        for row in rows:
            candidates[cls].append({**row, "source_a": a, "source_b": b, "class": cls})
    selected, used = [], set()
    for cls in CLASSES:
        for low in (True, False):
            pool = [r for r in candidates[cls] if (r["iou"] < .3 if low else r["iou"] >= .5)]
            pool.sort(key=lambda r: rank(f'{r["id"]}:{r["source_a"]}:{r["source_b"]}', seed))
            pairs, count = set(), 0
            for diverse in (True, False):
                for row in pool:
                    pair = row["source_a"], row["source_b"]
                    if row["id"] in used or (diverse and pair in pairs):
                        continue
                    selected.append(row)
                    used.add(row["id"])
                    pairs.add(pair)
                    count += 1
                    if count >= per_class // 2:
                        break
                if count >= per_class // 2:
                    break
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/detection/v3_source"))
    parser.add_argument("--registry", type=Path, default=Path("data/curated/dental_registry_v1/manifest.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--per-source-class", type=int, default=12)
    parser.add_argument("--shared-per-class", type=int, default=12)
    args = parser.parse_args()
    if args.per_source_class < 4 or args.per_source_class % 4 or args.shared_per_class < 2 or args.shared_per_class % 2:
        parser.error("Use a multiple of 4 per source/class and a positive even shared count")
    rows = json.loads((args.data / "provenance.json").read_text(encoding="utf8"))
    rows = {ident: row for ident, row in rows.items() if row["split"] in {"train", "valid"}}
    paths = {p.stem: p for split in ("train", "valid") for p in (args.data / "images" / split).iterdir()}
    args.output.mkdir(parents=True, exist_ok=False)
    source = source_sample(rows, args.seed, args.per_source_class)
    cards = []
    for n, item in enumerate(source, 1):
        item["card"] = f"S{n:03}"
        title = f'{item["card"]}  {item["source"]} | {item["class"]}'
        subtitle = f'{item["split"]} | {100 * area(item["box"]):.1f}% of image | {item["original_label"]}'
        cards.append(render(paths[item["id"]], [(item["box"], "#20E56D")], title, subtitle))
    sheets(cards, args.output / "sources", "Source annotations | green: selected reference")
    shared = shared_sample(args.registry, set(rows), args.seed, args.shared_per_class)
    cards = []
    for n, item in enumerate(shared, 1):
        item["card"] = f"C{n:03}"
        title = f'{item["card"]}  {item["class"]} | {item["source_a"]}'
        subtitle = f'Orange: {item["source_b"]} | IoU {item["iou"]:.2f}'
        cards.append(render(paths[item["id"]], [(item["a_box"], "#20E56D"),
                            (item["b_box"], "#FF9A26")], title, subtitle))
    sheets(cards, args.output / "shared", "Shared photo | green: source A | orange: source B")
    manifest = {"seed": args.seed, "source_sampling": "One box per image, balanced across area quartiles within source/class.",
                "shared_sampling": "Deliberately samples low and high IoU pairs across classes and source pairs.",
                "source": source, "shared": shared}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(f"Created {len(source)} source cards and {len(shared)} shared-photo cards in {args.output}")


if __name__ == "__main__":
    main()
