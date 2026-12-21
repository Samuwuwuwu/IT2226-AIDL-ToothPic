"""Compare candidate and active-split box sizes by source and finding."""

import argparse
import json
import math
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from audit_roboflow_candidates import ARCHIVES, CLASSES, ROOT, font, load_lines, read_export


def area(box):
    x, y, X, Y = box
    return max(0., X - x) * max(0., Y - y) * 100


def color(percent):
    t = min(1., max(0., (math.log10(max(percent, .1)) + 1) / 3))
    lo, hi = (239, 246, 255), (30, 64, 175)
    return tuple(round(a + (b - a) * t) for a, b in zip(lo, hi))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=ROOT / "archives")
    parser.add_argument("--split", type=Path, default=Path("data/splits/dental_family_agreement_v1"))
    parser.add_argument("--output", type=Path, default=Path("ml/results/roboflow_candidate_audit_v3"))
    args = parser.parse_args()
    values = defaultdict(lambda: defaultdict(list))
    for part in ("train", "valid", "test"):
        for row in load_lines(args.split / f"{part}.jsonl"):
            for a in row["annotations"]:
                if a["target"] in CLASSES:
                    values[("active", a["source"])][a["target"]].append(area(a["box"]))
    for source, name in ARCHIVES.items():
        with zipfile.ZipFile(args.archives / name) as archive:
            rows, _ = read_export(source, archive)
            for row in rows:
                for a in row["boxes"]:
                    values[("candidate", source)][a["target"]].append(area(a["box"]))
    stats = {}
    for (kind, source), classes in values.items():
        stats.setdefault(kind, {})[source] = {
            c: {"boxes": len(v), "p25_pct": round(float(np.percentile(v, 25)), 3),
                "median_pct": round(float(np.median(v)), 3), "p75_pct": round(float(np.percentile(v, 75)), 3)}
            for c, v in classes.items() if v}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "annotation_scale.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf8")
    rows = [("active", s) for s in sorted(stats.get("active", {}))] + [("candidate", s) for s in ARCHIVES]
    cell, left, top, step = 130, 250, 135, 49
    canvas = Image.new("RGB", (left + len(CLASSES) * cell + 20, top + len(rows) * step + 65), "#f8fafc")
    draw = ImageDraw.Draw(canvas)
    heading, regular, small = font(25), font(16), font(13)
    draw.text((20, 14), "Box size by source and finding", font=heading, fill="#0f172a")
    draw.text((20, 50), "Median box area as % of image. Small text is raw box count. Darker means larger.",
              font=regular, fill="#475569")
    for i, c in enumerate(CLASSES):
        x = left + i * cell
        label = {"tooth_discoloration": "discoloration", "mouth_ulcer": "ulcer"}.get(c, c)
        draw.text((x + 5, 95), label, font=regular, fill="#0f172a")
    for i, (kind, source) in enumerate(rows):
        y = top + i * step
        if i and rows[i - 1][0] != kind:
            draw.line((15, y - 4, canvas.width - 15, y - 4), fill="#16a34a", width=3)
        draw.text((20, y + 10), source.replace("_", " "), font=regular, fill="#0f172a")
        for j, c in enumerate(CLASSES):
            x = left + j * cell
            s = stats.get(kind, {}).get(source, {}).get(c)
            draw.rectangle((x + 2, y, x + cell - 3, y + step - 4), fill=color(s["median_pct"]) if s else "#e2e8f0")
            if s:
                ink = "white" if s["median_pct"] > 15 else "#0f172a"
                draw.text((x + 8, y + 2), f'{s["median_pct"]:.1f}%', font=regular, fill=ink)
                draw.text((x + 8, y + 23), f'n={s["boxes"]}', font=small, fill=ink)
    draw.text((20, canvas.height - 42), "Above green line: current selected boxes. Below: candidate exports, including variants.",
              font=small, fill="#475569")
    canvas.save(args.output / "annotation_scale.png")


if __name__ == "__main__":
    main()
