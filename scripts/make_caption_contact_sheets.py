"""Compare source images with selected Florence caption phrases on local sheets."""

from __future__ import annotations

import argparse
import json
import sys
from html import escape
from pathlib import Path

from create_visual_audit import card, describe, save_sheet

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

from aidl_ml.annotation.schemas import load_annotations
from aidl_ml.datasets.manifest import ImageStore

PHRASES = (("caption_ulcer", "a small pale spot"), ("caption_tooth", "a dark area"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--captions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Output must be new or empty")
    records = sorted(load_annotations(args.reference), key=lambda r: (r.original_label or "", r.relative_path))
    rows = json.loads(args.captions.read_text(encoding="utf-8"))["results"]
    probes = {(r["image_id"], r["probe"]): r for r in rows}
    if len(probes) != len(rows):
        parser.error("Duplicate image and probe pairs")
    for record in records:
        if any((record.image_id, probe) not in probes for probe, _ in PHRASES):
            parser.error(f"Missing caption probe for {record.image_id}")
    args.output.mkdir(parents=True, exist_ok=True)
    entries = []
    cards = []
    with ImageStore(args.images) as store:
        for number, record in enumerate(records, 1):
            with store.image(record.relative_path) as image:
                if image.size != (record.width, record.height):
                    raise ValueError("Image dimensions do not match annotations")
                cards.append(card(image, f"#{number} source", detail=f"Image label {record.original_label}"))
                for probe, phrase in PHRASES:
                    predictions = probes[(record.image_id, probe)]["predictions"]
                    boxes = [p["box"] for p in predictions
                             if p["box"] is not None and p["phrase"].strip().lower() == phrase]
                    detail = " | ".join(describe(phrase, box, image.size) for box in boxes)
                    cards.append(card(image, f"#{number} {phrase}", boxes,
                                      detail=detail or "No exact phrase returned"))
            if number % 2 == 0 or number == len(records):
                name = f"{(number + 1) // 2:02d}.png"
                save_sheet(args.output / name, cards, 3)
                entries.append(f'<article><h2>Images {max(1, number - 1) if number % 2 == 0 else number}'
                               f'{"-" + str(number) if number % 2 == 0 else ""}</h2>'
                               f'<a href="{name}"><img loading="lazy" src="{name}" '
                               f'alt="Caption comparison sheet {escape(name)}"></a></article>')
                cards = []
    (args.output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Florence caption comparisons</title>'
        '<style>body{font:16px system-ui;background:#171c22;color:#eee;margin:2rem;max-width:1500px}'
        'img{width:100%;height:auto}article{background:#242a32;padding:1rem;margin:1rem 0}'
        'h2{font-size:1.1rem}</style><h1>Florence caption comparisons</h1>'
        '<p>Each row shows the source, the generated pale-spot phrase and the generated dark-area phrase. '
        'The captions supply these descriptions in advance. Image labels are unverified.</p>'
        + "".join(entries) + "\n", encoding="utf-8")
    print(f"Created caption comparisons for {len(records)} images in {args.output}")


if __name__ == "__main__":
    main()
