"""Compare original school folder counts with source spatial photo families."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont

from aidl_ml.dataset_screen import resolve_canonical_label
from aidl_ml.detection import CLASSES

ROOT = Path("data/audits/dental_photo_families_v1")


def main():
    group_of = {}
    with (ROOT / "families.jsonl").open(encoding="utf8") as stream:
        for group in map(json.loads, stream):
            group_of.update({i: group["family_id"] for i in group["members"]})
    school_ids = {}
    with Path("data/curated/dental_registry_v1/manifest.jsonl").open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            for evidence in row["evidence"]:
                if evidence["source"] == "school":
                    school_ids[evidence["name"]] = row["image_id"]
    original, school_groups = Counter(), defaultdict(set)
    with ZipFile("data/dataset.zip") as archive:
        for name in archive.namelist():
            parts = name.split("/")
            if len(parts) < 3 or Path(name).suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                continue
            target = resolve_canonical_label(parts[-2])
            if target is None or name not in school_ids:
                raise ValueError(f"Unmapped school image {name}")
            original[target] += 1
            school_groups[target].add(group_of[school_ids[name]])
    source_summary = json.loads(Path("ml/results/dental_family_provenance_v1/summary.json").read_text(encoding="utf8"))
    source_counts = {c: sum(source_summary["after"]["by_class_primary_source"][c].values()) for c in CLASSES}
    result = {"school_original": dict(original), "school_candidate_families": {c: len(v) for c, v in school_groups.items()},
              "source_spatial_candidate_families": source_counts,
              "note": "School labels are folder-level, source labels are spatial. Families can overlap across series. "
                      "Candidate groups may contain false matches. Qwen filtering is not applied."}
    out = Path("ml/results/dental_school_comparison_v1")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf8")
    image = Image.new("RGB", (1250, 960), "white")
    draw = ImageDraw.Draw(image)

    def text(x, y, s, size=16, bold=False):
        try:
            font = ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf", size)
        except OSError:
            font = ImageFont.load_default(size=size)
        draw.text((x, y), str(s), font=font, fill="#172033")

    text(25, 18, "School images compared with source annotations", 29, True)
    text(25, 60, "School folders contain image labels. Source counts use spatial annotations.", 17)
    series = [("Original school images", "#2563eb", original),
              ("School candidate families", "#60a5fa", {c: len(v) for c, v in school_groups.items()}),
              ("Source spatial candidate families", "#0f766e", source_counts)]
    for j, (label, color, _) in enumerate(series):
        x = 25 + j * 360
        draw.rectangle((x, 105, x + 18, 123), fill=color)
        text(x + 25, 103, label)
    classes = list(CLASSES) + ["normal"]
    for i, c in enumerate(classes):
        y = 160 + i * 96
        text(25, y + 20, c.replace("_", " ").title(), 18, True)
        for j, (_, color, values) in enumerate(series):
            n = values.get(c, 0)
            yy = y + j * 25
            if n:
                draw.rectangle((260, yy, 260 + n * .26, yy + 18), fill=color)
            text(270 + n * .26, yy - 2, n, 15)
    text(25, 925, "Candidate families can overlap across series. Zero source boxes means no counted annotation.", 15)
    image.save("docs/figures/dental_school_comparison.png")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
