"""Plot held-out images linked to training by the high-agreement copy rule."""

import argparse
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def plot(pairs, provenance, output, summary):
    population = Counter((r["split"], r["sources"][0]) for r in provenance.values())
    linked = {(p["query"], p["splits"][0], p["sources"][0][0]) for p in pairs
              if p["splits"][1] == "train" and p["correlation"] >= .95
              and p["inliers"] >= 35 and p["inlier_fraction"] >= .5}
    flagged = Counter((split, source) for _, split, source in linked)
    sources = sorted({s for _, s in population}, key=lambda s: -(flagged["valid", s] + flagged["test", s]))
    groups = {s: {split: {"flagged": flagged[split, s], "total": population[split, s]}
                  for split in ("valid", "test")} for s in sources}
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text(json.dumps(groups, indent=2) + "\n", encoding="utf8")
    image = Image.new("RGB", (1450, 940), "#f1f5f9")
    draw = ImageDraw.Draw(image)

    def text(x, y, value, size=16, color="#253449", anchor=None):
        try:
            font = ImageFont.truetype("segoeui.ttf", size)
        except OSError:
            font = ImageFont.load_default(size=size)
        draw.text((x, y), value, font=font, fill=color, anchor=anchor)

    text(35, 16, "Held-out photos with a high-agreement training match", 30)
    text(36, 57, "Per primary source | unique photos flagged / photos in the split", 17, "#526176")
    for x, label, color in ((36, "Validation", "#215fc1"), (190, "Test", "#b9501b")):
        draw.rounded_rectangle((x, 91, x + 15, 106), 4, fill=color)
        text(x + 23, 87, label, 17, color)
    left, right = 330, 1260
    for tick in range(6):
        x = left + (right - left) * tick / 5
        draw.line((x, 135, x, 850), fill="#d6dfe9")
        text(x, 862, f"{tick * 20}%", 14, "#526176", "mt")
    for i, source in enumerate(sources):
        y = 142 + i * 54
        text(35, y + 17, source, 17, anchor="lm")
        for j, (split, color) in enumerate((("valid", "#215fc1"), ("test", "#b9501b"))):
            n, total = flagged[split, source], population[split, source]
            yy = y + j * 22
            end = left + (right - left) * n / total if total else left
            if end > left:
                draw.rectangle((left, yy, end, yy + 16), fill=color)
            text(1280, yy + 8, f"{n}/{total}", 15, color, "lm")
    text(35, 897, "Candidate matches use geometry and pixel correlation. The audit can miss copies and may flag some false matches.",
         16, "#526176")
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, default=Path("data/detection/v3_family_agreement/provenance.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    plot(json.loads(args.pairs.read_text(encoding="utf8"))["pairs"], json.loads(args.provenance.read_text(encoding="utf8")),
         args.output, args.summary)
