"""Plot the fixed and F2 box-level operating points from a localization audit."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def chart_font(size, bold=False, scale=2):
    names = ("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size * scale)
        except OSError:
            pass
    return ImageFont.load_default(size=size * scale)


def plot(report, output, coverage_output=None):
    modes = report["modes"]
    classes = list(modes["fixed"]["classes"])
    scale = 2
    image = Image.new("RGB", (1440 * scale, 780 * scale), "#f1f5f9")
    draw = ImageDraw.Draw(image)

    def font(size, bold=False):
        return chart_font(size, bold, scale)

    def text(x, y, label, size=16, color="#253449", bold=False, anchor=None):
        draw.text((round(x * scale), round(y * scale)), label, font=font(size, bold),
                  fill=color, anchor=anchor)

    def line(points, color, width=1):
        draw.line([(round(x * scale), round(y * scale)) for x, y in points],
                  fill=color, width=width * scale)

    def rect(bounds, color, radius=0):
        draw.rounded_rectangle(tuple(round(v * scale) for v in bounds),
                               radius=radius * scale, fill=color)

    fixed, f2 = "#215fc1", "#b9501b"
    text(40, 24, "ToothPic | Localization tradeoff", 32, bold=True)
    text(42, 72, f'{report["images"]:,} validation photos | same checkpoint and references', 18, "#526176")
    for x, color, label in ((42, fixed, "Fixed 0.25"), (248, f2, "Per-class image F2 thresholds")):
        rect((x, 116, x + 14, 130), color, 7)
        text(x + 23, 110, label, 16, color, True)

    panels = ((40, 714, "Strict box recall", "strict_recall"),
              (726, 1400, "Scope-adjusted box precision", "scoped_strict_precision"))
    for x0, x1, title, metric in panels:
        rect((x0, 156, x1, 696), "#ffffff", 14)
        text(x0 + 20, 171, title, 21, bold=True)
        left, right = x0 + (178 if metric == "strict_recall" else 46), x1 - 34

        def px(value):
            return left + value * (right - left)

        for tick in range(6):
            xx = px(tick / 5)
            line([(xx, 220), (xx, 647)], "#e1e7ef")
            text(xx, 657, f"{tick * 20}%", 13, "#526176", anchor="mt")
        for i, cls in enumerate(classes):
            y = 245 + i * 60
            if metric == "strict_recall":
                label = cls.replace("tooth_discoloration", "tooth discoloration").replace("mouth_ulcer", "mouth ulcer")
                text(x0 + 18, y, label, 15, bold=True, anchor="lm")
            values = [modes[mode]["classes"][cls][metric] for mode in ("fixed", "f2")]
            if any(value is None for value in values):
                continue
            line([(px(values[0]), y), (px(values[1]), y)], "#9aaac0", 3)
            for value, color, offset in ((values[0], fixed, -12), (values[1], f2, 12)):
                xx = px(value)
                rect((xx - 5, y - 5, xx + 5, y + 5), color, 5)
                text(xx, y + offset, f"{value:.0%}", 13, color, True,
                     anchor="mb" if offset < 0 else "mt")
    text(42, 715, "Strict = same class and box IoU >= 0.50. Precision excludes unmatched out-of-scope predictions.", 16, "#526176")
    text(42, 741, "Source coverage is assumed. Unmatched boxes may be unlabeled findings. F2 thresholds target image recognition.", 15, "#526176")
    output.parent.mkdir(parents=True, exist_ok=True)
    image.resize((1440, 780), Image.Resampling.LANCZOS).save(output, optimize=True)

    if coverage_output is None:
        return
    image = Image.new("RGB", (1440 * scale, 780 * scale), "#f1f5f9")
    draw = ImageDraw.Draw(image)
    text(40, 24, "ToothPic | Where do the reference boxes go?", 32, bold=True)
    text(42, 72, "Validation references matched at each operating point", 18, "#526176")
    colors = ("#215fc1", "#218474", "#d8e0e9")
    for x, color, label in zip((42, 225, 475), colors, ("Strict IoU >= 0.50", "Center-only match", "Unmatched reference")):
        rect((x, 116, x + 14, 130), color, 4)
        text(x + 22, 110, label, 16, "#253449", True)
    rect((40, 156, 1400, 702), "#ffffff", 14)
    left, right = 300, 1350
    for i, cls in enumerate(classes):
        y = 200 + i * 67
        text(60, y + 14, cls.replace("tooth_discoloration", "tooth discoloration").replace("mouth_ulcer", "mouth ulcer"),
             17, bold=True, anchor="lm")
        for j, mode in enumerate(("fixed", "f2")):
            counts = modes[mode]["classes"][cls]
            refs = counts.get("references", 0)
            if not refs:
                continue
            strict, center = counts.get("strict_matches", 0), counts.get("center_extra", 0)
            values = (strict, center, refs - strict - center)
            yy = y + j * 25
            text(left - 12, yy + 10, "0.25" if j == 0 else "F2", 13, "#526176", anchor="rm")
            start = left
            for value, color in zip(values, colors):
                end = start + (right - left) * value / refs
                if end > start:
                    rect((start, yy, end, yy + 20), color)
                if value / refs >= .065:
                    text((start + end) / 2, yy + 10, f"{value / refs:.0%}", 12,
                         "#253449" if color == colors[2] else "#ffffff", True, anchor="mm")
                start = end
    text(42, 719, "Center-only adds same-class pairs after strict matching. A large box can pass the center check.", 16, "#526176")
    text(42, 745, "Percentages use available references. Unmatched references and predictions can reflect annotation limitations.",
         15, "#526176")
    coverage_output.parent.mkdir(parents=True, exist_ok=True)
    image.resize((1440, 780), Image.Resampling.LANCZOS).save(coverage_output, optimize=True)


def plot_sources(report, output):
    groups = report["reference_sources"]["f2"]
    classes = list(report["modes"]["fixed"]["classes"])
    sources = sorted(groups, key=lambda s: -sum(c["references"] for c in groups[s].values()))
    scale, width, height = 2, 1440, 250 + 42 * len(sources) + 90
    image = Image.new("RGB", (width * scale, height * scale), "#f1f5f9")
    draw = ImageDraw.Draw(image)

    def text(x, y, value, size=16, color="#253449", bold=False, anchor=None):
        draw.text((round(x * scale), round(y * scale)), value, font=chart_font(size, bold, scale),
                  fill=color, anchor=anchor)

    def rect(bounds, color):
        draw.rounded_rectangle(tuple(round(v * scale) for v in bounds), radius=5 * scale, fill=color)

    def shade(value):
        low, high = (229, 239, 250), (25, 75, 151)
        return tuple(round(a + (b - a) * value) for a, b in zip(low, high))

    text(40, 24, "ToothPic | Localization by source", 32, bold=True)
    text(42, 72, "F2 thresholds, strict IoU >= 0.50 | percentage and reference count", 18, "#526176")
    text(42, 108, "Each reference is attributed to its recorded source in the merged view.", 16, "#526176")
    left, cell = 310, 156
    labels = {"tooth_discoloration": ("Tooth", "discoloration"), "mouth_ulcer": ("Mouth", "ulcer")}
    for j, cls in enumerate(classes):
        label = labels.get(cls, (cls.capitalize(), ""))
        for k, part in enumerate(label):
            text(left + j * cell + cell / 2, 164 + 19 * k, part, 15, bold=True, anchor="mm")
    for i, source in enumerate(sources):
        y = 214 + i * 42
        text(42, y + 16, source, 16, bold=True, anchor="lm")
        for j, cls in enumerate(classes):
            x = left + j * cell
            counts = groups[source].get(cls, {})
            refs = counts.get("references", 0)
            if not refs:
                rect((x + 3, y, x + cell - 3, y + 36), "#e2e8f0")
                text(x + cell / 2, y + 18, "-", 15, "#64748b", anchor="mm")
                continue
            value = counts.get("strict_matches", 0) / refs
            rect((x + 3, y, x + cell - 3, y + 36), shade(value))
            text(x + cell / 2, y + 18, f"{value:.0%} ({refs})", 15,
                 "#ffffff" if value > .55 else "#253449", True, anchor="mm")
    text(42, height - 72, "A dash means no references of that class from the source. Small counts are unstable.",
         16, "#526176")
    text(42, height - 45, "Merged annotations can carry evidence from multiple sources. This chart uses the recorded source.",
         15, "#526176")
    output.parent.mkdir(parents=True, exist_ok=True)
    image.resize((width, height), Image.Resampling.LANCZOS).save(output, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--coverage-output", type=Path)
    parser.add_argument("--source-output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf8"))
    plot(report, args.output, args.coverage_output)
    if args.source_output:
        plot_sources(report, args.source_output)
