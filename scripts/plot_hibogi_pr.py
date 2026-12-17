"""Plot COCO interpolated precision-recall curves for the shared benchmark."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from evaluate_hibogi_benchmark import coco_evaluation, select_predictions, xywh_to_xyxy

SERIES = (("dino", "caries", "#2563eb"), ("dino", "visual", "#0891b2"),
          ("florence", "caries", "#dc2626"), ("florence", "visual", "#d97706"))


def panel(curves, x, y, width, height, maximum, clip_id):
    parts = [(f'<defs><clipPath id="{clip_id}"><rect x="{x}" y="{y}" width="{width}" '
              f'height="{height}"/></clipPath></defs>')]
    for i in range(6):
        fraction = maximum * i / 5
        px, py = x + width * i / 5, y + height * (1 - i / 5)
        parts.append(f'<path d="M {px} {y} v {height} M {x} {py} h {width}" stroke="#dbe3ed" fill="none"/>')
        parts.append(f'<text x="{px}" y="{y + height + 20}" text-anchor="middle">{fraction:.1f}</text>')
        parts.append(f'<text x="{x - 9}" y="{py + 5}" text-anchor="end">{fraction:.1f}</text>')
    for label, color, points, _ in curves:
        coords = " ".join(f"{x + r / maximum * width:.2f},{y + height - p / maximum * height:.2f}"
                          for r, p in points)
        parts.append(f'<polyline points="{coords}" stroke="{color}" stroke-width="2.5" fill="none" '
                     f'clip-path="url(#{clip_id})"/>')
    parts.append(f'<text x="{x + width / 2}" y="{y + height + 43}" text-anchor="middle">Recall</text>')
    parts.append(f'<text transform="translate({x - 44} {y + height / 2}) rotate(-90)" '
                 'text-anchor="middle">Precision</text>')
    return "".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--dino", type=Path, required=True)
    parser.add_argument("--florence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    reference = json.loads((args.benchmark / "reference.coco.json").read_text(encoding="utf-8"))
    images = {i["id"]: i for i in reference["images"]}
    refs = defaultdict(list)
    for a in reference["annotations"]:
        refs[a["image_id"]].append({"bbox": a["bbox"], "box": xywh_to_xyxy(a["bbox"]), "grade": a["icdas"]})
    runs = {}
    for name, path in (("dino", args.dino), ("florence", args.florence)):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for variant in ("caries", "visual"):
            runs[name, variant] = {r["image_id"]: select_predictions(r["predictions"], "query_all")
                                   for r in rows if r["variant"] == variant}
            if set(runs[name, variant]) != set(images):
                parser.error(f"Incomplete {name} {variant} run")
    curves = []
    for name, variant, color in SERIES:
        evaluator = coco_evaluation(set(images), images, runs[name, variant], refs)
        precision = evaluator.eval["precision"][0, :, 0, 0, 2]
        points = [(float(r), float(p)) for r, p in zip(evaluator.params.recThrs, precision, strict=True) if p >= 0]
        ap = sum(p for _, p in points) / len(points)
        curves.append((f"{name} {variant}", color, points, ap))
    legend = "".join(f'<line x1="{90 + (i % 2) * 395}" y1="{565 + (i // 2) * 24}" '
                     f'x2="{118 + (i % 2) * 395}" y2="{565 + (i // 2) * 24}" stroke="{color}" stroke-width="3"/>'
                     f'<text x="{128 + (i % 2) * 395}" y="{570 + (i // 2) * 24}">{label} | AP50 {ap:.2%}</text>'
                     for i, (label, color, _, ap) in enumerate(curves))
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="900" height="635" viewBox="0 0 900 635">'
           '<rect width="900" height="635" fill="white"/><g font-family="Arial,sans-serif" font-size="14" fill="#17212f">'
           '<text x="55" y="35" font-size="23" font-weight="bold">HI Bogi precision-recall at IoU 0.5</text>'
           '<text x="55" y="59">COCO interpolated curves, query-assigned boxes, 465 images</text>'
           '<text x="90" y="91" font-weight="bold">Full range</text>'
           '<text x="510" y="91" font-weight="bold">Detail, 0 to 0.5</text>'
           + panel(curves, 90, 105, 340, 390, 1.0, "full")
           + panel(curves, 510, 105, 340, 390, 0.5, "detail") + legend + '</g></svg>\n')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(svg, encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
