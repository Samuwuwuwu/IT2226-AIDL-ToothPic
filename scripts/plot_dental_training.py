"""Plot saved YOLO epoch metrics and the selected model's final test scores."""

import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def font(size, bold=False):
    try:
        return ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf", size)
    except OSError:
        return ImageFont.load_default()


def read_epochs(run):
    with (run / "results.csv").open(encoding="utf8", newline="") as stream:
        return [{k.strip(): v.strip() for k, v in row.items()}
                for row in csv.DictReader(stream) if all(v is not None for v in row.values())]


def plot(partial, standard, test, output):
    runs = (("Partial loss", read_epochs(partial), "#b46b30"),
            ("Standard loss", read_epochs(standard), "#247c86"))
    metrics = (("Box mAP50", "metrics/mAP50(B)"), ("Box mAP50-95", "metrics/mAP50-95(B)"),
               ("Box precision", "metrics/precision(B)"), ("Box recall", "metrics/recall(B)"))
    image = Image.new("RGB", (1450, 1010), "#f3f6f8")
    draw = ImageDraw.Draw(image)
    draw.text((38, 20), "ToothPic | YOLO11s training comparison", font=font(34, True), fill="#17313e")
    draw.text((38, 67), "Validation metrics by epoch | seed 42", font=font(20), fill="#506575")
    for i, (name, _, color) in enumerate(runs):
        x = 940 + 230 * i
        draw.line((x, 81, x + 27, 81), fill=color, width=5)
        draw.text((x + 34, 69), name, font=font(19), fill="#17313e")
    for panel, (title, key) in enumerate(metrics):
        x0 = 38 + (panel % 2) * 700
        y0 = 114 + (panel // 2) * 395
        draw.rounded_rectangle((x0, y0, x0 + 680, y0 + 375), 14, fill="white")
        draw.text((x0 + 22, y0 + 13), title, font=font(22, True), fill="#17313e")
        left, right, top, bottom = x0 + 69, x0 + 649, y0 + 55, y0 + 322
        x = lambda epoch: left + (right - left) * epoch / 50
        y = lambda value: bottom - (bottom - top) * value
        for tick in range(6):
            value = tick / 5
            draw.line((left, y(value), right, y(value)), fill="#dfe7eb", width=2)
            draw.text((left - 8, y(value)), f"{value:.1f}", font=font(15), fill="#506575", anchor="rm")
            draw.line((x(tick * 10), top, x(tick * 10), bottom), fill="#e6edf0", width=2)
            draw.text((x(tick * 10), bottom + 8), str(tick * 10), font=font(15), fill="#506575", anchor="mt")
        for _, rows, color in runs:
            points = [(x(int(row["epoch"])), y(float(row[key]))) for row in rows]
            if len(points) > 1:
                draw.line(points, fill=color, width=4, joint="curve")
    report = json.loads(test.read_text(encoding="utf8"))
    box = report["overall"]
    recall = report["image_level"]["micro"]["recall"]
    draw.text((38, 918), f"Final test | Standard loss | mAP50 {box['map50']:.3f} | "
              f"mAP50-95 {box['map50_95']:.3f} | image recall {recall:.3f}",
              font=font(22, True), fill="#17313e")
    draw.text((38, 952), "Test scores use the selected checkpoint. Image recall uses confidence 0.25.",
              font=font(17), fill="#506575")
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("ml/runs/detection")
    parser.add_argument("--partial", type=Path, default=root / "canonical_yolo11s_baseline")
    parser.add_argument("--standard", type=Path, default=root / "canonical_yolo11s_standard")
    parser.add_argument("--test", type=Path, default=root / "canonical_yolo11s_standard_test/metrics.json")
    parser.add_argument("--output", type=Path, default=Path("ml/results/canonical_yolo11s_comparison.png"))
    args = parser.parse_args()
    plot(args.partial, args.standard, args.test, args.output)
