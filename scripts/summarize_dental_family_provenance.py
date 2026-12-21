"""Chart source-annotated image counts before and after candidate photo grouping."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from aidl_ml.detection import CLASSES
from build_dental_registry import PRIORITY

NAMES = ("Caries", "Calculus", "Hypodontia", "Mouth ulcer", "Tooth discoloration", "Gingivitis", "Plaque")
COLORS = ("#2563eb", "#0f766e", "#7c3aed", "#db2777", "#b45309", "#be123c", "#9333ea",
          "#0284c7", "#15803d", "#a16207", "#c2410c", "#4d7c0f", "#6d28d9")
LABELS = {"hibogi": "HI BOGI", "kaggle": "Kaggle Oral Diseases", "lesi": "Lesi Intraoral",
          "gingivitisseg": "GingivitisSeg", "ods": "ODS", "autooral": "Autooral", "oraltrid": "OralTriD",
          "oral_diseases_2": "Oral Diseases 2", "dental_dataset": "Dental Dataset",
          "hypodontia": "Hypodontia", "discoloration": "Discoloritation",
          "focused_calculus": "Focused calculus", "focused_discoloration": "Focused discoloration"}


def collect(registry, families):
    images = {}
    with registry.open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            labels = defaultdict(set)
            for a in row["annotations"]:
                if a["target"] in CLASSES and a["kind"] != "pseudo" and a["source"] != "school_pseudo":
                    labels[a["target"]].add(a["source"])
            images[row["image_id"]] = labels
    before = [dict(labels) for labels in images.values()]
    after, seen = [], set()
    with families.open(encoding="utf8") as stream:
        for family in map(json.loads, stream):
            labels = defaultdict(set)
            for ident in family["members"]:
                if ident in seen:
                    raise ValueError("Repeated family member")
                seen.add(ident)
                for target, sources in images[ident].items():
                    labels[target].update(sources)
            after.append(dict(labels))
    if seen != set(images):
        raise ValueError("Families do not cover the registry")

    def counts(records):
        exclusive, coverage = {}, {}
        for target in CLASSES:
            primary, all_sources = Counter(), Counter()
            for record in records:
                sources = record.get(target, set())
                if sources:
                    primary[min(sources, key=lambda s: (PRIORITY.get(s, 999), s))] += 1
                    all_sources.update(sources)
            exclusive[target], coverage[target] = dict(primary), dict(all_sources)
        return {"positive_images": sum(bool(r) for r in records), "by_class_primary_source": exclusive,
                "by_class_all_sources": coverage}

    return {"retained_registry_images": len(before), "candidate_families": len(after),
            "before": counts(before), "after": counts(after),
            "note": "Active source annotations only. Each image or family counts once per class. "
                    "Stacked colors use registry source priority for overlapping sources. "
                    "All-source counts overlap. Candidate groups can contain errors. Qwen is not applied."}


def chart(summary, directory):
    width, height = 1300, 1060
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)

    def font(size, bold=False):
        try:
            return ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf", size)
        except OSError:
            return ImageFont.load_default(size=size)

    def text(x, y, value, size=16, bold=False, color="#172033"):
        draw.text((x, y), value, font=font(size, bold), fill=color)

    text(28, 20, "Source-annotated dental images", 30, True)
    text(28, 62, "Before grouping and after candidate photo-family grouping", 18)
    text(28, 90, "One count per class per image or family. Classes can overlap. Qwen filtering is not applied.", 15)
    text(28, 119, "Colors show the highest-priority source when a class has multiple sources.", 15)
    sources = sorted({s for phase in ("before", "after") for counts in summary[phase]["by_class_primary_source"].values()
                      for s in counts}, key=lambda s: (PRIORITY.get(s, 999), s))
    colors = {s: COLORS[i % len(COLORS)] for i, s in enumerate(sources)}
    maximum = max(sum(v.values()) for phase in ("before", "after")
                  for v in summary[phase]["by_class_primary_source"].values())
    left, span, top, row_height = 315, 835, 178, 94
    for tick in range(0, ((maximum + 999) // 1000) * 1000 + 1, 1000):
        x = left + span * tick / (((maximum + 999) // 1000) * 1000)
        draw.line((x, top - 18, x, top + row_height * len(CLASSES) - 8), fill="#e2e8f0", width=1)
        text(x - 12, top - 42, str(tick), 14)
    scale = span / (((maximum + 999) // 1000) * 1000)
    for i, target in enumerate(CLASSES):
        y = top + i * row_height
        text(28, y + 18, NAMES[i], 19, True)
        for j, phase in enumerate(("before", "after")):
            yy = y + j * 31
            text(225, yy + 1, phase.capitalize(), 15)
            counts = summary[phase]["by_class_primary_source"][target]
            x = left
            for source in sources:
                end = x + counts.get(source, 0) * scale
                if end > x:
                    draw.rectangle((round(x), yy, max(round(x), round(end) - 1), yy + 23), fill=colors[source])
                x = end
            text(x + 7, yy, str(sum(counts.values())), 16, True)
    text(28, 852, "Source legend", 19, True)
    for i, source in enumerate(sources):
        x, y = 28 + (i % 4) * 315, 890 + (i // 4) * 30
        draw.rectangle((x, y + 3, x + 18, y + 20), fill=colors[source])
        text(x + 25, y, LABELS.get(source, source), 15)
    directory.mkdir(parents=True, exist_ok=True)
    image.save(directory / "dental_family_provenance.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=Path("data/curated/dental_registry_v1/manifest.jsonl"))
    parser.add_argument("--families", type=Path, default=Path("data/audits/dental_photo_families_v1/families.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("ml/results/dental_family_provenance_v1"))
    parser.add_argument("--figures", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    summary = collect(args.registry, args.families)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf8")
    chart(summary, args.figures)
    print(json.dumps({phase: {c: sum(v.values()) for c, v in summary[phase]["by_class_primary_source"].items()}
                      for phase in ("before", "after")}, indent=2))


if __name__ == "__main__":
    main()
