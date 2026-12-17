"""Create local source/box comparison sheets for matching teacher runs."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from html import escape
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

from aidl_ml.annotation.schemas import ImageRecord, clip_xyxy, load_annotations
from aidl_ml.datasets.manifest import ImageStore

COLORS = {
    "calculus": "#00e5ff",
    "caries": "#ff4040",
    "mouth_ulcer": "#ffe000",
    "tooth_discoloration": "#67ff62",
}
SHORT = {"calculus": "CAL", "caries": "CAR", "mouth_ulcer": "ULC", "tooth_discoloration": "DIS"}
WIDTH, HEIGHT = 480, 330
CELL_HEIGHT = 410


def panel(image: Image.Image, record: ImageRecord | None, title: str) -> Image.Image:
    canvas = Image.new("RGB", (WIDTH, CELL_HEIGHT), "#20242a")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 5), title[:72], fill="white")
    if record is None:
        draw.text((8, 35), "Run missing this image", fill="white")
        return canvas
    fitted = ImageOps.contain(image, (WIDTH - 8, HEIGHT), Image.Resampling.LANCZOS)
    left = (WIDTH - fitted.width) // 2
    top = 24 + (HEIGHT - fitted.height) // 2
    canvas.paste(fitted, (left, top))
    if record.findings:
        sx, sy = fitted.width / record.width, fitted.height / record.height
        for i, finding in enumerate(record.findings, 1):
            x1, y1, x2, y2 = finding.box
            coords = (left + x1 * sx, top + y1 * sy, left + x2 * sx, top + y2 * sy)
            color = COLORS.get(finding.finding_class, "white")
            draw.rectangle(coords, outline=color, width=3)
            tag = f"{i}:{SHORT.get(finding.finding_class, '?')}"
            draw.text((coords[0] + 2, coords[1] + 1), tag, fill=color, stroke_width=2, stroke_fill="black")
    counts = Counter(f.finding_class for f in record.findings if f.status != "rejected")
    text = ", ".join(f"{SHORT.get(k, k)} {v}" for k, v in sorted(counts.items()))
    draw.text((8, 357), f"Boxes: {sum(counts.values())}  {text}"[:75], fill="white")
    scores = [f.confidence for f in record.findings if f.confidence is not None]
    detail = record.skipped_reason or (
        f"Score range {min(scores):.2f}-{max(scores):.2f}" if scores else "No per-box scores"
    )
    draw.text((8, 379), detail[:75], fill="#b9c2cc")
    fitted.close()
    return canvas


def raw_panel(image: Image.Image, predictions: list[dict], title: str) -> Image.Image:
    canvas = Image.new("RGB", (WIDTH, CELL_HEIGHT), "#20242a")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 5), title[:72], fill="white")
    fitted = ImageOps.contain(image, (WIDTH - 8, HEIGHT), Image.Resampling.LANCZOS)
    left = (WIDTH - fitted.width) // 2
    top = 24 + (HEIGHT - fitted.height) // 2
    canvas.paste(fitted, (left, top))
    sx, sy = fitted.width / image.width, fitted.height / image.height
    for i, item in enumerate(predictions, 1):
        box = clip_xyxy(item.get("box"), *image.size)
        if box is None:
            continue
        x1, y1, x2, y2 = box
        coords = (left + x1 * sx, top + y1 * sy, left + x2 * sx, top + y2 * sy)
        draw.rectangle(coords, outline="#ff9d3b", width=3)
        draw.text((coords[0] + 2, coords[1] + 1), str(i), fill="#ff9d3b",
                  stroke_width=2, stroke_fill="black")
    draw.text((8, 357), f"Raw boxes: {len(predictions)}", fill="white")
    phrase = predictions[0].get("phrase", "") if predictions else "No raw predictions"
    draw.text((8, 379), phrase[:72], fill="#b9c2cc")
    fitted.close()
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="Source image folder or ZIP")
    parser.add_argument("--run", action="append", required=True, metavar="NAME=ANNOTATIONS_JSON")
    parser.add_argument("--raw-run", action="append", default=[], metavar="NAME=RAW_JSON",
                        help="Add a panel with unfiltered teacher boxes")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=2, choices=[1, 2, 3])
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Output must be new or empty")
    runs = []
    for value in args.run:
        name, sep, filename = value.partition("=")
        if not sep or not name or not filename:
            parser.error("Each --run must be NAME=ANNOTATIONS_JSON")
        runs.append((name, load_annotations(Path(filename))))
    base = sorted(runs[0][1], key=lambda r: (r.original_label or "", r.relative_path))
    lookup = [{r.image_id: r for r in records} for _, records in runs]
    raw_runs = []
    for value in args.raw_run:
        name, sep, filename = value.partition("=")
        if not sep or not name or not filename:
            parser.error("Each --raw-run must be NAME=RAW_JSON")
        by_image: dict[str, list[dict]] = {}
        for item in json.loads(Path(filename).read_text(encoding="utf-8")):
            by_image.setdefault(item["image_id"], []).append(item)
        raw_runs.append((name, by_image))
    args.output.mkdir(parents=True, exist_ok=True)
    index = []
    pages = []
    with ImageStore(args.images) as store:
        for start in range(0, len(base), args.rows):
            batch = base[start:start + args.rows]
            sheet = Image.new("RGB", (WIDTH * (len(runs) + len(raw_runs) + 1),
                                      CELL_HEIGHT * len(batch)), "black")
            for row, record in enumerate(batch):
                number = start + row + 1
                index.append({"number": number, "image_id": record.image_id,
                              "label": record.original_label, "relative_path": record.relative_path})
                with store.image(record.relative_path) as image:
                    if image.size != (record.width, record.height):
                        raise ValueError(f"Source dimensions differ for {record.image_id}")
                    for col, title in enumerate(["Source", *(name for name, _ in runs)]):
                        entry = record if col == 0 else lookup[col - 1].get(record.image_id)
                        if entry and (entry.width, entry.height) != image.size:
                            raise ValueError(f"Run dimensions differ for {record.image_id}")
                        if col == 0:
                            entry = ImageRecord(record.image_id, record.relative_path, record.dataset_source,
                                                record.source_split, record.original_label, record.width, record.height)
                        heading = f"#{number} {record.original_label or 'unlabelled'} | {title}"
                        with panel(image, entry, heading) as cell:
                            sheet.paste(cell, (col * WIDTH, row * CELL_HEIGHT))
                    for col, (name, by_image) in enumerate(raw_runs, len(runs) + 1):
                        with raw_panel(image, by_image.get(record.image_id, []),
                                       f"#{number} {record.original_label} | {name}") as cell:
                            sheet.paste(cell, (col * WIDTH, row * CELL_HEIGHT))
            filename = f"sheet_{start // args.rows + 1:02d}.png"
            sheet.save(args.output / filename)
            sheet.close()
            pages.append(filename)
    (args.output / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    links = "".join(f'<li><a href="{p}">{p}</a></li>' for p in pages)
    (args.output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Teacher review</title>'
        '<h1>Teacher review</h1><p>Local image review sheets</p><ul>' + links + "</ul>"
        + "<p>" + escape(", ".join(f"{v} {k}" for k, v in COLORS.items())) + "</p>\n",
        encoding="utf-8",
    )
    print(f"Created {len(pages)} sheets for {len(base)} images in {args.output}")


if __name__ == "__main__":
    main()
