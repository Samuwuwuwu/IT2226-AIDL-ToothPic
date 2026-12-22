"""Plot the local box consistency audit without opening any dental images."""

import argparse
import csv
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from aidl_ml.detection import CLASSES

BG, INK, MUTED, GRID = "#f5f7fb", "#17243b", "#52647b", "#d8e0eb"
COLORS = {"train": "#087f8c", "valid": "#b96a13", "test": "#7952b3"}
SPLITS = tuple(COLORS)
NAMES = {"tooth_discoloration": "Discoloration", "mouth_ulcer": "Mouth ulcer"}


def label(name):
    return NAMES.get(name, name.replace("_", " ").capitalize())


def font(size, bold=False):
    paths = ["C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
             else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    for path in paths:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def canvas(width, height):
    image = Image.new("RGB", (width, height), BG)
    return image, ImageDraw.Draw(image)


def heading(draw, title, subtitle):
    draw.text((28, 16), title, font=font(27, True), fill=INK)
    draw.text((29, 55), subtitle, font=font(15), fill=MUTED)


def legend(draw, x, y):
    for split, color in COLORS.items():
        draw.rounded_rectangle((x, y + 3, x + 13, y + 16), radius=3, fill=color)
        draw.text((x + 19, y), split, font=font(14), fill=INK)
        x += 91


def distribution(rows, output):
    values = {(r["class"], r["split"]): r for r in rows
              if r["view"] == "export" and r["source"] == "ALL" and r["split"] in SPLITS}
    image, draw = canvas(1120, 560)
    heading(draw, "Known labels by class", "Locked export | bars count boxes, numbers also show positive photos")
    legend(draw, 815, 22)
    maximum = max(sum(int(values.get((target, split), {}).get("boxes", 0)) for split in SPLITS)
                  for target in CLASSES)
    left, right = 210, 930
    for i, target in enumerate(CLASSES):
        y = 105 + i * 61
        draw.text((28, y + 8), label(target), font=font(17, True), fill=INK)
        x = left
        for split, color in COLORS.items():
            row = values.get((target, split), {})
            n = int(row.get("boxes", 0))
            end = x + (right - left) * n / maximum
            if n:
                draw.rectangle((x, y + 5, end, y + 28), fill=color)
            x = end
        total = sum(int(values.get((target, s), {}).get("boxes", 0)) for s in SPLITS)
        photos = sum(int(values.get((target, s), {}).get("images", 0)) for s in SPLITS)
        draw.text((min(x + 8, 1000), y + 5), f"{total:,}", font=font(15, True), fill=INK)
        draw.text((left, y + 30), f"{photos:,} positive photos", font=font(13), fill=MUTED)
    draw.text((28, 535), "Missing class labels are unknown. A photo can contribute to multiple classes.",
              font=font(13), fill=MUTED)
    image.save(output / "class_distribution.png")


def heatmap(rows, output):
    values = {(r["source"], r["class"]): int(r["images"]) for r in rows
              if r["view"] == "photo_primary" and r["split"] == "all" and r["source"] != "ALL"}
    sources = sorted({s for s, _ in values})
    cell, left, top, step = 123, 215, 120, 31
    image, draw = canvas(left + len(CLASSES) * cell + 24, top + len(sources) * step + 46)
    heading(draw, "Photo source by class", "All splits | positive photos by selected photo source | darker means more photos")
    maximum = max(values.values())
    for j, target in enumerate(CLASSES):
        draw.text((left + j * cell + 5, 90), label(target), font=font(13, True), fill=INK)
    for i, source in enumerate(sources):
        y = top + i * step
        draw.text((28, y + 4), source, font=font(15), fill=INK)
        for j, target in enumerate(CLASSES):
            n = values.get((source, target), 0)
            t = math.log1p(n) / math.log1p(maximum) if n else 0
            lo, hi = (232, 237, 245), (8, 99, 120)
            color = tuple(round(a + (b - a) * t) for a, b in zip(lo, hi))
            x = left + j * cell
            draw.rectangle((x + 2, y + 1, x + cell - 3, y + step - 2), fill=color)
            if n:
                draw.text((x + 8, y + 4), f"{n:,}", font=font(14, True), fill="white" if t > .55 else INK)
    draw.text((28, image.height - 32), "Photos can have more than one class. Blank cells have no known positive labels.",
              font=font(13), fill=MUTED)
    image.save(output / "source_class_heatmap.png")


def class_boxes(rows, target, output):
    selected = [r for r in rows if r["class"] == target and r["split"] in SPLITS]
    lookup = {(r["view"], r["source"], r["split"]): r for r in selected}
    sources = sorted({r["source"] for r in selected if r["view"] == "source_representative"
                      and r["source"] != "ALL"},
                     key=lambda s: (-int(lookup.get(("source_representative", s, "train"), {}).get("boxes", 0)), s))
    groups = [("Exported targets", "export", "ALL")] + [(s, "source_representative", s) for s in sources]
    measures = [("area", "Box area (% of image)"), ("boxes_per_image", "Boxes / positive photo"),
                ("aspect", "Pixel aspect ratio")]
    limits = {}
    for measure, _ in measures[1:]:
        maximum = max((float(r[measure + "_p90"]) for r in selected), default=1)
        limits[measure] = max(2, math.ceil(maximum / 2) * 2)
    left, panel, top, step = 245, 365, 144, 64
    image, draw = canvas(left + 3 * panel + 22, top + len(groups) * step + 51)
    heading(draw, f"{label(target)} | box geometry",
            "Thin line p10-p90, thick line p25-p75, dot median. Source rows use one aligned source image per photo.")
    legend(draw, image.width - 298, 23)
    starts = [left + i * panel + 14 for i in range(3)]
    span = panel - 44
    count_ticks = [2 ** i for i in range(math.ceil(math.log2(limits["boxes_per_image"])) + 1)]
    limits["boxes_per_image"] = count_ticks[-1]
    ticks = ([.001, .01, .1, 1, 10, 100], count_ticks,
             [1 + (limits["aspect"] - 1) * i / 4 for i in range(5)])

    def position(value, measure, start):
        if measure == "area":
            t = (math.log10(max(.001, min(100, value * 100))) + 3) / 5
        elif measure == "aspect":
            t = (value - 1) / (limits[measure] - 1)
        else:
            t = math.log2(max(1, value)) / math.log2(limits[measure])
        return start + max(0, min(1, t)) * span

    for (measure, title), start, marks in zip(measures, starts, ticks):
        draw.text((start, 88), title, font=font(16, True), fill=INK)
        for tick in marks:
            x = position(tick / 100 if measure == "area" else tick, measure, start)
            draw.line((x, top - 16, x, top + len(groups) * step - 4), fill=GRID)
            txt = f"{tick:g}"
            draw.text((x, 114), txt, font=font(12), fill=MUTED, anchor="mt")
    for i, (source, view, key) in enumerate(groups):
        y = top + i * step
        if i == 0:
            draw.line((20, y + step - 5, image.width - 18, y + step - 5), fill="#9cabc0", width=2)
        draw.text((28, y + 4), source, font=font(16, True), fill=INK)
        counts = "/".join(f"{int(lookup.get((view, key, s), {}).get('boxes', 0)):,}" for s in SPLITS)
        draw.text((28, y + 27), f"boxes {counts}", font=font(12), fill=MUTED)
        for k, (split, color) in enumerate(COLORS.items()):
            row = lookup.get((view, key, split))
            if not row:
                continue
            cy = y + 8 + k * 15
            for (measure, _), start in zip(measures, starts):
                xs = [position(float(row[measure + "_" + q]), measure, start)
                      for q in ("p10", "p25", "p50", "p75", "p90")]
                draw.line((xs[0], cy, xs[4], cy), fill=color, width=1)
                draw.line((xs[1], cy, xs[3], cy), fill=color, width=4)
                draw.ellipse((xs[2] - 3, cy - 3, xs[2] + 3, cy + 3), fill=color)
    draw.text((28, image.height - 32), "Counts are train/valid/test. Area and boxes/photo use log scales. "
              "Source rows can overlap.", font=font(13), fill=MUTED)
    image.save(output / ("boxes_" + target + ".png"))


def agreement(rows, output):
    selected = [r for r in rows if r["split"] == "train"]
    selected.sort(key=lambda r: -(int(r["left_broad_multi"]) + int(r["right_broad_multi"])))
    selected = selected[:16]
    image, draw = canvas(1120, 165 + len(selected) * 38)
    heading(draw, "Largest source disagreements in training",
            "Existing refined rule | count of broad boxes containing two distinct boxes from the other source")
    draw.rectangle((760, 23, 773, 36), fill=COLORS["train"])
    draw.text((780, 20), "left source", font=font(14), fill=INK)
    draw.rectangle((878, 23, 891, 36), fill=COLORS["valid"])
    draw.text((898, 20), "right source", font=font(14), fill=INK)
    maximum = max(int(r["left_broad_multi"]) + int(r["right_broad_multi"]) for r in selected) or 1
    for i, r in enumerate(selected):
        y = 98 + i * 38
        title = f"{label(r['class'])} | {r['left_source']} / {r['right_source']}"
        draw.text((25, y + 5), title, font=font(14), fill=INK)
        x = 530
        for field, color in (("left_broad_multi", COLORS["train"]), ("right_broad_multi", COLORS["valid"])):
            n = int(r[field])
            end = x + 420 * n / maximum
            if n:
                draw.rectangle((x, y + 5, end, y + 23), fill=color)
            x = end
        draw.text((min(x + 6, 1010), y + 4), str(int(r["left_broad_multi"]) + int(r["right_broad_multi"])),
                  font=font(14, True), fill=INK)
    draw.text((25, image.height - 32), "Counts describe source evidence before merging. Full pair results are in agreement.csv.",
              font=font(13), fill=MUTED)
    image.save(output / "source_disagreement.png")


def preprocessing(rows, output):
    selected = [r for r in rows if r["split"] == "train"]
    sources = sorted({r["photo_source"] for r in selected},
                     key=lambda s: -sum(int(r["photos"]) for r in selected if r["photo_source"] == s))
    colors = {"source_native": "#087f8c", "source_unaugmented": "#7952b3",
              "unverified": "#b96a13", "transformed": "#c04b59"}
    image, draw = canvas(1050, 150 + len(sources) * 30 + 40)
    heading(draw, "Training photo provenance",
            "Selected photo source and recorded originality status | upstream history may be unknown")
    for i, (status, color) in enumerate(colors.items()):
        x = 28 + i * 240
        draw.rectangle((x, 87, x + 13, 100), fill=color)
        draw.text((x + 20, 83), status, font=font(14), fill=INK)
    maximum = max(sum(int(r["photos"]) for r in selected if r["photo_source"] == s) for s in sources)
    for i, source in enumerate(sources):
        y = 125 + i * 30
        draw.text((28, y + 2), source, font=font(15), fill=INK)
        x = 235
        for status, color in colors.items():
            n = sum(int(r["photos"]) for r in selected
                    if r["photo_source"] == source and r["originality"] == status)
            end = x + 690 * n / maximum
            if n:
                draw.rectangle((x, y + 3, end, y + 23), fill=color)
            x = end
        total = sum(int(r["photos"]) for r in selected if r["photo_source"] == source)
        draw.text((x + 7, y + 1), f"{total:,}", font=font(14, True), fill=INK)
    draw.text((28, image.height - 30), "Statuses come from the existing dataset policy. No screening step changes pixels.",
              font=font(13), fill=MUTED)
    image.save(output / "photo_preprocessing.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("ml/results/dental_box_consistency"))
    args = parser.parse_args()
    with (args.input / "boxes.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    with (args.input / "agreement.csv").open(encoding="utf8", newline="") as f:
        pairs = list(csv.DictReader(f))
    with (args.input / "photo_preprocessing.csv").open(encoding="utf8", newline="") as f:
        photos = list(csv.DictReader(f))
    distribution(rows, args.input)
    heatmap(rows, args.input)
    for target in CLASSES:
        class_boxes(rows, target, args.input)
    agreement(pairs, args.input)
    preprocessing(photos, args.input)


if __name__ == "__main__":
    main()
