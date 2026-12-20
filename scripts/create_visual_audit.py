"""Build local, readable contact sheets with isolated boxes and image context."""

from __future__ import annotations

import argparse
import json
import math
import sys
import textwrap
from html import escape
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

from aidl_ml.annotation.schemas import clip_xyxy, load_annotations
from aidl_ml.datasets.manifest import ImageStore

W, H, IMAGE_H = 480, 370, 278
COLORS = ("#ff5252", "#36dcff", "#ffe04c", "#a5ff70", "#f397ff", "#ffa458")


def font(size: int):
    try:
        return ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


TITLE, BODY = font(18), font(15)


def area(box, size):
    return (box[2] - box[0]) * (box[3] - box[1]) / (size[0] * size[1])


def card(image, title, boxes=(), detail="", zoom=None):
    """Draw boxes in source coordinates. A zoom is a source-space rectangle."""
    canvas = Image.new("RGB", (W, H), "#20252b")
    draw = ImageDraw.Draw(canvas)
    draw.text((9, 5), title[:50], font=TITLE, fill="white")
    bounds = zoom or (0, 0, *image.size)
    with image.crop(bounds) as crop:
        fitted = ImageOps.contain(crop, (W - 12, IMAGE_H), Image.Resampling.LANCZOS)
        left, top = (W - fitted.width) // 2, 32 + (IMAGE_H - fitted.height) // 2
        canvas.paste(fitted, (left, top))
        sx, sy = fitted.width / crop.width, fitted.height / crop.height
        fitted.close()
    for i, box in enumerate(boxes):
        if box is None:
            continue
        x1, y1, x2, y2 = box
        coords = (left + (x1 - bounds[0]) * sx, top + (y1 - bounds[1]) * sy,
                  left + (x2 - bounds[0]) * sx, top + (y2 - bounds[1]) * sy)
        color = COLORS[i % len(COLORS)]
        draw.rectangle(coords, outline=color, width=3)
        draw.text((coords[0] + 3, coords[1] + 2), str(i + 1), font=BODY,
                  fill=color, stroke_width=2, stroke_fill="black")
    for i, line in enumerate(textwrap.wrap(detail, width=61)[:3]):
        draw.text((9, 313 + i * 17), line, font=BODY, fill="#d6e1ec")
    return canvas


def contact(cards, columns):
    sheet = Image.new("RGB", (W * columns, H * math.ceil(len(cards) / columns)), "#101419")
    for i, item in enumerate(cards):
        sheet.paste(item, ((i % columns) * W, (i // columns) * H))
        item.close()
    return sheet


def context_box(box, size):
    x1, y1, x2, y2 = box
    dx, dy = max((x2 - x1) * 0.7, size[0] * 0.06), max((y2 - y1) * 0.7, size[1] * 0.06)
    return (max(0, int(x1 - dx)), max(0, int(y1 - dy)),
            min(size[0], math.ceil(x2 + dx)), min(size[1], math.ceil(y2 + dy)))


def describe(label, box, size, score=None):
    score_text = f"score {score:.3f}" if score is not None else "no score"
    return f"{label} | {score_text} | area {area(box, size):.1%}"


def save_sheet(path, cards, columns):
    with contact(cards, columns) as sheet:
        sheet.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--dino", type=Path, required=True)
    parser.add_argument("--florence-guided", type=Path, required=True)
    parser.add_argument("--florence-raw", type=Path, required=True)
    parser.add_argument("--probe", action="append", default=[], metavar="NAME=PROBE_JSON")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Output must be new or empty")
    dino = sorted(load_annotations(args.dino), key=lambda r: (r.original_label or "", r.relative_path))
    guided = {r.image_id: r for r in load_annotations(args.florence_guided)}
    raw = {}
    for item in json.loads(args.florence_raw.read_text(encoding="utf-8")):
        raw.setdefault(item["image_id"], []).append(item)
    probes = []
    for spec in args.probe:
        name, sep, filename = spec.partition("=")
        if not sep or not name or not name.replace("_", "").isalnum():
            parser.error("Each probe needs an alphanumeric NAME=PROBE_JSON")
        probes.append((name, json.loads(Path(filename).read_text(encoding="utf-8"))["results"]))
    args.output.mkdir(parents=True, exist_ok=True)
    index = []
    with ImageStore(args.images) as store:
        for number, record in enumerate(dino, 1):
            index.append({"number": number, "image_id": record.image_id,
                          "label": record.original_label, "path": record.relative_path})
            with store.image(record.relative_path) as image:
                if image.size != (record.width, record.height):
                    raise ValueError("Image dimensions do not match annotations")
                findings = sorted(record.findings, key=lambda f: f.confidence if f.confidence is not None else -1,
                                  reverse=True)
                florence = guided[record.image_id]
                raw_boxes = [clip_xyxy(p.get("box"), *image.size) for p in raw.get(record.image_id, [])]
                overview = [
                    card(image, f"#{number} source", detail=f"Image label {record.original_label}"),
                    card(image, f"#{number} DINO open", [f.box for f in findings],
                         detail=" | ".join(f"{i + 1} {f.finding_class} {f.confidence or 0:.2f}"
                                           for i, f in enumerate(findings)) if findings else "No mapped boxes"),
                    card(image, f"#{number} Florence guided", [f.box for f in florence.findings],
                         detail=florence.skipped_reason or ", ".join(f.finding_class for f in florence.findings)),
                    card(image, f"#{number} Florence open raw", raw_boxes,
                         detail=raw[record.image_id][0]["phrase"] if record.image_id in raw else "No raw boxes"),
                ]
                save_sheet(args.output / f"{number:02d}_overview.png", overview, 2)
                crops = [card(image, f"#{number} source", detail=f"Image label {record.original_label}")]
                for i, finding in enumerate(findings, 1):
                    crops.append(card(image, f"DINO box {i}", [finding.box],
                                      describe(finding.finding_class, finding.box, image.size, finding.confidence),
                                      zoom=context_box(finding.box, image.size)))
                for i, finding in enumerate(florence.findings, 1):
                    crops.append(card(image, f"Florence guided box {i}", [finding.box],
                                      describe(finding.finding_class, finding.box, image.size),
                                      zoom=context_box(finding.box, image.size)))
                save_sheet(args.output / f"{number:02d}_crops.png", crops, 3)
                for name, results in probes:
                    selected = [r for r in results if r["image_id"] == record.image_id]
                    for row in (r for r in selected if r["probe"].startswith("caption_")):
                        valid = [p for p in row["predictions"] if p["box"] is not None]
                        for start in range(0, len(valid), 6):
                            cards = [card(image, f"#{number} source", detail=f"Image label {record.original_label}")]
                            for p in valid[start:start + 6]:
                                cards.append(card(image, f"{row['probe']} | {p['phrase']}", [p["box"]],
                                                  describe(p["phrase"], p["box"], image.size)))
                            save_sheet(args.output / f"{number:02d}_{name}_{row['probe']}_{start // 6 + 1}.png",
                                       cards, 3)
                    selected = [r for r in selected if not r["probe"].startswith("caption_")]
                    for start in range(0, len(selected), 6):
                        cards = [card(image, f"#{number} source", detail=f"Image label {record.original_label}")]
                        for row in selected[start:start + 6]:
                            predictions = sorted(row["predictions"], key=lambda p: p["score"] if p["score"] is not None else -1,
                                                 reverse=True)
                            valid = [p for p in predictions if p["box"] is not None]
                            detail = f"{len(valid)} boxes"
                            if valid:
                                best = valid[0]
                                detail += " | " + describe(best["phrase"], best["box"], image.size, best["score"])
                            cards.append(card(image, f"{name} {row['probe']}", [p["box"] for p in valid[:6]], detail))
                        save_sheet(args.output / f"{number:02d}_{name}_{start // 6 + 1}.png", cards, 3)
    (args.output / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    entries = []
    for record in index:
        number = record["number"]
        label = escape(record["label"] or "unlabelled")
        links = [f'<a href="{number:02d}_overview.png">Overview</a>',
                 f'<a href="{number:02d}_crops.png">Isolated crops</a>']
        for name, _ in probes:
            for path in sorted(args.output.glob(f"{number:02d}_{name}_*.png")):
                links.append(f'<a href="{path.name}">{escape(name)} {path.stem.rsplit("_", 1)[-1]}</a>')
        entries.append(f'<article><h2>#{number} {label}</h2>'
                       f'<a href="{number:02d}_overview.png"><img loading="lazy" '
                       f'src="{number:02d}_overview.png" alt="Overview for image {number}"></a>'
                       f'<p>{" | ".join(links)}</p></article>')
    (args.output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Visual audit</title>'
        '<style>body{font:16px system-ui;background:#171c22;color:#eee;margin:2rem}'
        'main{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:1rem}'
        'article{background:#242a32;padding:1rem;border-radius:8px}img{width:100%;height:auto}'
        'a{color:#8ed6ff}h2{font-size:1.1rem}</style><h1>Visual audit</h1>'
        '<p>Open each overview or isolated crop sheet to inspect the source and proposals. '
        'Probe sheets show raw outputs. Image labels are unverified.</p><main>' + "".join(entries) + "</main>\n",
        encoding="utf-8",
    )
    print(f"Created visual audit for {len(dino)} images in {args.output}")


if __name__ == "__main__":
    main()
