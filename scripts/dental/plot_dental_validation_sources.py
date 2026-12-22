"""Summarize the saved validation evaluation by source without running inference."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from aidl_ml.detection import CLASSES
from plot_dental_box_consistency import INK, MUTED, canvas, font, heading, label


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_rows(report):
    for source, subset in sorted(report["sources"].items()):
        for target in CLASSES:
            metrics = subset["metrics"]["classes"].get(target)
            if metrics is not None:
                yield {"source": source, "class": target, "subset_photos": subset["images"],
                       "reference_boxes": metrics.get("reference_boxes", ""),
                       **{key: metrics[key] for key in ("ap50", "ap50_95", "precision", "recall")}}


def plot(rows, output):
    sources = sorted({r["source"] for r in rows})
    values = {(r["source"], r["class"]): r for r in rows}
    left, cell, top, step = 245, 128, 132, 44
    image, draw = canvas(left + len(CLASSES) * cell + 22, top + len(sources) * step + 48)
    heading(draw, "Validation box AP50 by source subset",
            "Saved selected checkpoint | cells show AP50 and merged reference boxes")
    draw.text((28, 82), "Source subsets overlap. Blank cells have no reported class metric.",
              font=font(14), fill=MUTED)
    for j, target in enumerate(CLASSES):
        draw.text((left + j * cell + 5, 105), label(target), font=font(13, True), fill=INK)
    for i, source in enumerate(sources):
        y = top + i * step
        subset_photos = next(r["subset_photos"] for r in rows if r["source"] == source)
        draw.text((28, y + 3), source, font=font(15, True), fill=INK)
        draw.text((28, y + 23), f"{subset_photos:,} photos", font=font(12), fill=MUTED)
        for j, target in enumerate(CLASSES):
            x = left + j * cell
            row = values.get((source, target))
            t = min(1, max(0, row["ap50"])) if row else 0
            lo, hi = (226, 233, 243), (8, 99, 120)
            color = tuple(round(a + (b - a) * t) for a, b in zip(lo, hi))
            draw.rectangle((x + 2, y + 1, x + cell - 3, y + step - 2), fill=color)
            if row:
                ink = "white" if t > .55 else INK
                draw.text((x + 8, y + 2), f"{row['ap50']:.3f}", font=font(15, True), fill=ink)
                draw.text((x + 8, y + 23), f"n={row['reference_boxes']}", font=font(12), fill=ink)
    draw.text((28, image.height - 33), "Darker means higher AP50. Labels come from the merged export on each subset.",
              font=font(13), fill=MUTED)
    image.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=Path(
        "ml/runs/detection/canonical_yolo11s_standard_val/metrics.json"))
    parser.add_argument("--report", type=Path, default=Path("ml/results/dental_box_consistency"))
    args = parser.parse_args()
    summary = json.loads((args.report / "summary.json").read_text(encoding="utf8"))
    metrics = json.loads(args.metrics.read_text(encoding="utf8"))
    if metrics["split"] != "val" or metrics["manifest_sha256"] != summary["manifest_sha256"]:
        raise ValueError("Expected validation metrics for the audited manifest")
    rows = list(source_rows(metrics))
    if not rows:
        raise ValueError("No source metrics were saved")
    with (args.report / "validation_source_ap50.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, args.report / "validation_source_ap50.png")
    provenance = {"manifest_sha256": metrics["manifest_sha256"],
                  "checkpoint_sha256": metrics["checkpoint_sha256"],
                  "metrics_file_sha256": digest(args.metrics),
                  "scope": "Saved validation source subsets with merged labels. Subsets can overlap."}
    (args.report / "validation_source_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
