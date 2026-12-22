"""Plot saved validation metrics without running the model."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from aidl_ml.detection import CLASSES
from plot_dental_box_consistency import GRID, INK, MUTED, canvas, font, heading, label

TEAL, GOLD, PURPLE, BLUE = "#087f8c", "#b96a13", "#7952b3", "#3567b2"


def f1(precision, recall):
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def class_rows(report):
    for target in CLASSES:
        image = report["image_level"]["classes"][target]
        box = report["overall"]["classes"][target]
        yield {"class": target, "positive_photos": image["positive_images"],
               "image_hits": image["tp"], "image_misses": image["fn"],
               "unknown_photos": image["unknown"], "unknown_predictions": image["unknown_predictions"],
               "image_recall": image["recall"], "box_precision": box["precision"],
               "box_recall": box["recall"], "box_f1": f1(box["precision"], box["recall"]),
               "box_ap50": box["ap50"], "box_ap50_95": box["ap50_95"]}


def image_recall(rows, output, confidence):
    image, draw = canvas(1080, 560)
    heading(draw, "Image-level class recall",
            f"Validation | confidence {confidence:.2f} | a class counts as found anywhere in the photo")
    draw.rectangle((30, 85, 44, 99), fill=TEAL)
    draw.text((51, 81), "Found", font=font(15), fill=INK)
    draw.rectangle((135, 85, 149, 99), fill=GOLD)
    draw.text((156, 81), "Missed", font=font(15), fill=INK)
    for i, row in enumerate(rows):
        y = 119 + i * 57
        draw.text((28, y + 6), label(row["class"]), font=font(17, True), fill=INK)
        start, span = 220, 630
        end = start + span * row["image_recall"]
        draw.rectangle((start, y + 5, end, y + 28), fill=TEAL)
        draw.rectangle((end, y + 5, start + span, y + 28), fill=GOLD)
        draw.text((865, y + 1), f"{row['image_recall']:.1%}", font=font(17, True), fill=INK)
        draw.text((865, y + 23), f"{row['image_hits']}/{row['positive_photos']} found",
                  font=font(13), fill=MUTED)
    draw.text((28, 530), "Only labeled positive photos are scored. Other class labels are unknown.",
              font=font(13), fill=MUTED)
    image.save(output)


def box_metrics(rows, output):
    image, draw = canvas(1120, 580)
    heading(draw, "Box metrics by class",
            "Validation | precision, recall and F1 use the YOLO reported operating point")
    measures = [("box_precision", "Precision", TEAL), ("box_recall", "Recall", GOLD),
                ("box_f1", "F1", PURPLE), ("box_ap50", "AP50", BLUE)]
    for i, (_, title, color) in enumerate(measures):
        x = 28 + i * 145
        draw.ellipse((x, 86, x + 13, 99), fill=color)
        draw.text((x + 20, 81), title, font=font(15), fill=INK)
    start, span, top = 225, 780, 129
    for tick in range(6):
        x = start + span * tick / 5
        draw.line((x, top, x, 527), fill=GRID)
        draw.text((x, 108), f"{tick / 5:.1f}", font=font(12), fill=MUTED, anchor="mt")
    for i, row in enumerate(rows):
        y = top + i * 56
        draw.text((28, y + 10), label(row["class"]), font=font(17, True), fill=INK)
        for j, (key, _, color) in enumerate(measures):
            x = start + span * row[key]
            cy = y + 4 + j * 11
            draw.line((start, cy, x, cy), fill=color, width=2)
            draw.ellipse((x - 3, cy - 3, x + 3, cy + 3), fill=color)
    draw.text((28, 548), "AP50 summarizes a precision-recall curve at IoU 0.50. F1 is the harmonic mean of precision and recall.",
              font=font(13), fill=MUTED)
    image.save(output)


def box_confusion(report, output):
    matrix = report["confusion_matrix"]
    n = len(CLASSES)
    if len(matrix) != n + 1 or any(len(row) != n + 1 for row in matrix):
        raise ValueError("Unexpected detection confusion matrix shape")
    image, draw = canvas(1110, 745)
    heading(draw, "Box confusion matrix",
            "Validation | rows are reference classes, columns are predictions | IoU above 0.50")
    draw.text((28, 81), "Cells show counts and the share of each reference class. Darker means a larger share.",
              font=font(14), fill=MUTED)
    names = [label(c) for c in CLASSES] + ["Missed"]
    left, top, cell, height = 180, 146, 112, 62
    for j, name in enumerate(names):
        draw.text((left + j * cell + cell / 2, 122), name, font=font(13, True), fill=INK, anchor="mt")
    for i, name in enumerate(names[:-1]):
        y = top + i * height
        draw.text((28, y + 18), name, font=font(16, True), fill=INK)
        total = sum(matrix[j][i] for j in range(n + 1))
        for j in range(n + 1):
            count = int(matrix[j][i])
            share = count / total if total else 0
            color = tuple(round(a + (b - a) * share) for a, b in zip((232, 237, 245), (8, 99, 120)))
            x = left + j * cell
            draw.rectangle((x + 2, y + 2, x + cell - 3, y + height - 3), fill=color)
            ink = "white" if share > .55 else INK
            draw.text((x + 8, y + 6), f"{count:,}", font=font(16, True), fill=ink)
            draw.text((x + 8, y + 30), f"{share:.1%}", font=font(13), fill=ink)
    y = top + n * height
    draw.text((28, y + 5), "Unmatched", font=font(15, True), fill=INK)
    draw.text((28, y + 25), "predictions", font=font(14), fill=MUTED)
    for j in range(n):
        x = left + j * cell
        draw.rectangle((x + 2, y + 2, x + cell - 3, y + height - 3), fill=GRID)
        draw.text((x + 8, y + 17), f"{int(matrix[j][n]):,}", font=font(16, True), fill=INK)
    draw.text((28, 669), "Box counts use the saved YOLO validation threshold of 0.001. Unmatched predictions can include unlabeled findings.",
              font=font(13), fill=MUTED)
    draw.text((28, 693), "There is no true-negative box count. Image-level recall uses a separate threshold.",
              font=font(13), fill=MUTED)
    image.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=Path("ml/runs/detection/canonical_yolo11s_standard_val/metrics.json"))
    parser.add_argument("--output", type=Path, default=Path("ml/results/dental_metric_snapshot"))
    args = parser.parse_args()
    report = json.loads(args.metrics.read_text(encoding="utf8"))
    if report["split"] != "val" or not report["image_level"]["classes"]:
        raise ValueError("Expected saved validation metrics")
    rows = list(class_rows(report))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "classes.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    image_recall(rows, args.output / "image_recall.png", report["image_level"]["confidence"])
    box_metrics(rows, args.output / "box_metrics.png")
    box_confusion(report, args.output / "box_confusion.png")
    with args.metrics.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    provenance = {"metrics_sha256": digest, "checkpoint_sha256": report["checkpoint_sha256"],
                  "manifest_sha256": report["manifest_sha256"], "split": "val",
                  "image_confidence": report["image_level"]["confidence"],
                  "box_confusion_confidence": 0.001, "box_confusion_iou": 0.5,
                  "notes": "Box confidence is the default for the pinned YOLO validation code. Image F1 is unknown."}
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
