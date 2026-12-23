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
        def x(epoch, left=left, right=right):
            return left + (right - left) * epoch / 50

        def y(value, bottom=bottom, top=top):
            return bottom - (bottom - top) * value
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


def plot_runs(paths, output):
    """Compare saved validation curves from matched runs."""
    local = all((p / "localization_metrics.json").is_file() for p in paths)
    if local:
        metadata = [json.loads((p / "localization_metrics.json").read_text(encoding="utf8")) for p in paths]
        matches = {(m["manifest_sha256"], m["seed"], m["epochs"], m["batch"], m["initial_checkpoint_sha256"],
                    m["script_sha256"], m["policy_sha256"], tuple(m["classes"]),
                    m["population"]["validation_images"], m["population"]["presentations_per_epoch"])
                   for m in metadata}
        if len(matches) != 1:
            raise ValueError("Local pilots must share validation, classes, initialization and step budget")
        sizes, seed = "640", metadata[0]["seed"]
        run_names = ["Source-selected" if m["mode"] == "gold" else m["mode"].title() for m in metadata]
        subtitle = f"Fixed validation and step budget | seed {seed} | {sizes} px | metric scales vary"
    else:
        metadata = [json.loads((p / "experiment.json").read_text(encoding="utf8")) for p in paths]
        populations = {(m["manifest_sha256"], m["training_view"]["population_sha256"], m["arguments"]["seed"])
                       for m in metadata}
        if len(populations) != 1:
            raise ValueError("Runs must share the manifest, training population and seed")
        sizes = ", ".join(str(s) for s in sorted({m["arguments"]["imgsz"] for m in metadata}))
        seed = metadata[0]["arguments"]["seed"]
        run_names = [p.name for p in paths]
        subtitle = f"Fixed validation split | seed {seed} | input sizes {sizes} px | metric scales vary"
    colors = ("#247c86", "#b46b30", "#7952b3", "#3567b2", "#b24868", "#50813d", "#d04b30", "#5b6578")
    labels = {"standard": "Standard", "masked": "Calculus mask", "geometry": "Source box medoid",
              "balanced": "Balanced sampling", "scoped": "Source-scoped loss", "scale02": "Scale 0.2",
              "768": "768 px", "weight05": "Class weight 0.5"}
    runs = [(labels.get(name.removeprefix("quality_pilot_").removesuffix("_s42"), name),
             read_epochs(p), colors[i % len(colors)]) for i, (p, name) in enumerate(zip(paths, run_names))]
    if not runs or any(not rows for _, rows, _ in runs):
        raise ValueError("Each run must contain epoch results")
    last = max(int(row["epoch"]) for _, rows, _ in runs for row in rows)
    metrics = (("Box mAP50-95", "metrics/mAP50-95(B)"), ("Box mAP50", "metrics/mAP50(B)"),
               ("Box precision", "metrics/precision(B)"), ("Box recall", "metrics/recall(B)"))
    panel_top = 112 + 28 * ((len(runs) + 3) // 4) + 20
    image = Image.new("RGB", (1450, panel_top + 850), "#f3f6f8")
    draw = ImageDraw.Draw(image)
    draw.text((38, 20), "ToothPic | Matched training pilots", font=font(34, True), fill="#17313e")
    draw.text((38, 66), subtitle, font=font(19), fill="#506575")
    for i, (name, _, color) in enumerate(runs):
        x, y = 40 + (i % 4) * 330, 112 + (i // 4) * 28
        draw.line((x, y, x + 24, y), fill=color, width=5)
        draw.text((x + 31, y - 12), name, font=font(17), fill="#17313e")
    for panel, (title, key) in enumerate(metrics):
        x0, y0 = 38 + (panel % 2) * 700, panel_top + (panel // 2) * 425
        draw.rounded_rectangle((x0, y0, x0 + 680, y0 + 402), 14, fill="white")
        draw.text((x0 + 22, y0 + 13), title, font=font(22, True), fill="#17313e")
        left, right, top, bottom = x0 + 67, x0 + 647, y0 + 55, y0 + 350
        highest = max(float(row[key]) for _, rows, _ in runs for row in rows)
        ceiling = min(1.0, max(0.2, int(highest * 24 + 1) / 20))
        def x(epoch, left=left, right=right):
            return left + (right - left) * epoch / last

        def y(value, bottom=bottom, top=top, ceiling=ceiling):
            return bottom - (bottom - top) * value / ceiling
        for tick in range(6):
            value = ceiling * tick / 5
            draw.line((left, y(value), right, y(value)), fill="#dfe7eb", width=2)
            draw.text((left - 8, y(value)), f"{value:.2f}", font=font(14), fill="#506575", anchor="rm")
        for epoch in range(last + 1) if last <= 12 else range(0, last + 1, max(1, last // 5)):
            draw.line((x(epoch), top, x(epoch), bottom), fill="#e6edf0", width=2)
            draw.text((x(epoch), bottom + 8), str(epoch), font=font(14), fill="#506575", anchor="mt")
        for _, rows, color in runs:
            points = [(x(int(row["epoch"])), y(float(row[key]))) for row in rows]
            if len(points) > 1:
                draw.line(points, fill=color, width=4, joint="curve")
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("ml/runs/detection")
    parser.add_argument("--partial", type=Path, default=root / "canonical_yolo11s_baseline")
    parser.add_argument("--standard", type=Path, default=root / "canonical_yolo11s_standard")
    parser.add_argument("--test", type=Path, default=root / "canonical_yolo11s_standard_test/metrics.json")
    parser.add_argument("--runs", type=Path, nargs="+", help="Compare the given saved runs")
    parser.add_argument("--output", type=Path, default=Path("ml/results/canonical_yolo11s_comparison.png"))
    args = parser.parse_args()
    if args.runs:
        plot_runs(args.runs, args.output)
    else:
        plot(args.partial, args.standard, args.test, args.output)
