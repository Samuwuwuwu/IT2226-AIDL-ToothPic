"""Chart raw ToothVLM confidence scores from a completed school run."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    policy = json.loads((args.run / "run.json").read_text(encoding="utf-8"))["pseudo_policy"]
    thresholds = policy["class_thresholds"]
    scores = {c: [] for c in thresholds}
    with (args.run / "toothvlm.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            for box in json.loads(line)["result"]:
                scores[box["canonical_class"]].append(box["score"])
    try:
        font = ImageFont.truetype("arial.ttf", 17)
        title = ImageFont.truetype("arial.ttf", 25)
    except OSError:
        font = title = ImageFont.load_default()
    canvas = Image.new("RGB", (1280, 800), "#f5f7fa")
    draw = ImageDraw.Draw(canvas)
    draw.text((30, 15), "ToothVLM raw confidence distributions", font=title, fill="#172333")
    draw.text((30, 49), "Bins of 0.05 | Red line = current class threshold | Each panel has its own count scale",
              font=font, fill="#39495b")
    for index, (name, values) in enumerate(sorted(scores.items())):
        x, y = 30 + index % 2 * 625, 90 + index // 2 * 350
        draw.rounded_rectangle((x, y, x + 600, y + 330), radius=10, fill="white")
        values.sort()
        n = len(values)
        median = values[n // 2] if n else 0
        draw.text((x + 16, y + 10), f"{name.replace('_', ' ').title()}  |  n={n:,}  median={median:.2f}",
                  font=font, fill="#172333")
        counts = [0] * 18
        for value in values:
            counts[min(17, max(0, int((value - 0.10 + 1e-9) / 0.05)))] += 1
        peak = max(counts) or 1
        left, top, right, bottom = x + 65, y + 50, x + 575, y + 280
        for step in range(5):
            yy = bottom - (bottom - top) * step / 4
            draw.line((left, yy, right, yy), fill="#e1e6ec")
            draw.text((x + 4, yy - 9), f"{round(peak * step / 4):,}", font=font, fill="#39495b")
        width = (right - left) / 18
        for j, count in enumerate(counts):
            xx = left + j * width
            draw.rectangle((xx + 1, bottom - count / peak * (bottom - top), xx + width - 1, bottom),
                           fill="#4285b8")
        for tick in (0.1, 0.3, 0.5, 0.7, 0.9, 1.0):
            xx = left + (tick - 0.1) / 0.9 * (right - left)
            draw.text((xx - 12, bottom + 5), f"{tick:.1f}", font=font, fill="#39495b")
        threshold = thresholds[name]
        xx = left + (threshold - 0.1) / 0.9 * (right - left)
        draw.line((xx, top, xx, bottom), fill="#c33439", width=3)
        draw.text((x + 70, y + 305), f"Threshold {threshold:.2f}  |  Below: {sum(v < threshold for v in values):,}",
                  font=font, fill="#a6252b")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output)


if __name__ == "__main__":
    main()
