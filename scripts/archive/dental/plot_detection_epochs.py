"""Plot recorded Ultralytics validation metrics from one or more runs."""

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


METRICS = (
    ("mAP50", "metrics/mAP50(B)"),
    ("mAP50:95", "metrics/mAP50-95(B)"),
    ("Precision", "metrics/precision(B)"),
    ("Recall", "metrics/recall(B)"),
)
COLORS = ("#245EC7", "#C25A22", "#24836B")
SCALE = 2


def plot(runs, output, epochs):
    series = []
    for name, path in runs:
        with Path(path).open(newline="", encoding="utf-8-sig") as stream:
            rows = [{k.strip(): v.strip() for k, v in row.items()}
                    for row in csv.DictReader(stream)]
        if not rows:
            raise ValueError(f"No epochs in {path}")
        series.append((name, rows))
    if not 1 <= len(series) <= len(COLORS):
        raise ValueError("Provide one to three runs")
    if any(int(row["epoch"]) > epochs for _, rows in series for row in rows):
        raise ValueError("Increase --epochs to include every recorded epoch")

    image = Image.new("RGB", (1280 * SCALE, 890 * SCALE), "#F2F5F9")
    draw = ImageDraw.Draw(image)

    def font(size, bold=False):
        for name in (("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else
                     ("segoeui.ttf", "DejaVuSans.ttf")):
            try:
                return ImageFont.truetype(name, size * SCALE)
            except OSError:
                pass
        return ImageFont.load_default(size=size * SCALE)

    def text(x, y, value, size=16, color="#253449", bold=False, anchor=None):
        draw.text((x * SCALE, y * SCALE), value, font=font(size, bold),
                  fill=color, anchor=anchor)

    def line(points, color, width=1):
        draw.line([(int(x * SCALE), int(y * SCALE)) for x, y in points],
                  fill=color, width=width * SCALE, joint="curve")

    def rectangle(bounds, color, outline=None, radius=0):
        bounds = tuple(int(v * SCALE) for v in bounds)
        draw.rounded_rectangle(bounds, radius=radius * SCALE, fill=color,
                               outline=outline, width=SCALE)

    text(42, 24, "ToothPic | Validation by epoch", 31, bold=True)
    text(44, 70, "YOLO11s - validation metrics from recorded results.csv files", 17, "#526176")
    for i, (name, rows) in enumerate(series):
        x, color = 44 + i * 385, COLORS[i]
        line([(x, 116), (x + 29, 116)], color, 3)
        text(x + 39, 104, f"{name} ({len(rows)}/{epochs} epochs)", 16, color, True)

    for i, (label, key) in enumerate(METRICS):
        x, y = 40 + (i % 2) * 610, 145 + (i // 2) * 350
        rectangle((x, y, x + 590, y + 332), "#FFFFFF", "#D8E0EA", 15)
        text(x + 20, y + 12, label, 21, bold=True)
        left, top, right, bottom = x + 64, y + 56, x + 563, y + 277

        def px(epoch):
            return left + (epoch - 1) * (right - left) / max(1, epochs - 1)

        def py(value):
            return bottom - value * (bottom - top)

        for tick in range(6):
            value, yy = tick / 5, py(tick / 5)
            line([(left, yy), (right, yy)], "#DFE5ED")
            text(left - 9, yy, f"{value:.1f}", 13, "#566478", anchor="rm")
        for epoch in sorted(set(range(1, epochs + 1, max(1, epochs // 7))) | {epochs}):
            xx = px(epoch)
            line([(xx, top), (xx, bottom)], "#EDF1F6")
            text(xx, bottom + 8, str(epoch), 13, "#566478", anchor="mt")
        line([(left, top), (left, bottom), (right, bottom)], "#9AA8BA")
        text((left + right) / 2, bottom + 31, "Epoch", 13, "#566478", anchor="mt")
        for j, (_, rows) in enumerate(series):
            points = [(px(int(row["epoch"])), py(float(row[key]))) for row in rows]
            if len(points) > 1:
                line(points, COLORS[j], 3)
            for xx, yy in points:
                rectangle((xx - 2.8, yy - 2.8, xx + 2.8, yy + 2.8), COLORS[j], radius=3)

    text(44, 858, "Validation metrics as recorded by Ultralytics. Runs may still be in progress.",
         15, "#526176")
    output.parent.mkdir(parents=True, exist_ok=True)
    image.resize((1280, 890), Image.Resampling.LANCZOS).save(output, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", required=True, help="LABEL=path/to/results.csv")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot([run.split("=", 1) for run in args.run], args.output, args.epochs)
