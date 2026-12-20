"""Local review previews for teacher proposals."""

from __future__ import annotations

from html import escape
from pathlib import Path

from PIL import ImageDraw

from aidl_ml.annotation.schemas import ImageRecord
from aidl_ml.datasets.manifest import ImageStore


def export_gallery(output: Path, records: list[ImageRecord], store: ImageStore, limit: int) -> None:
    if limit < 1:
        raise ValueError("Preview limit must be positive")
    output.mkdir(parents=True, exist_ok=True)
    cards = []
    for record in records[:limit]:
        with store.image(record.relative_path) as image:
            draw = ImageDraw.Draw(image)
            for finding in record.findings:
                x1, y1, x2, y2 = finding.box
                draw.rectangle((x1, y1, x2, y2), outline="#00ff80", width=3)
                score = "" if finding.confidence is None else f" {finding.confidence:.2f}"
                draw.text((x1 + 2, y1 + 2), finding.finding_class + score, fill="black",
                          stroke_width=2, stroke_fill="white")
            name = record.image_id + ".jpg"
            image.save(output / name, quality=90)
        label = escape(record.original_label or "unlabelled")
        cards.append(f'<figure><img src="{name}" loading="lazy"><figcaption>{label} | '
                     f'{len(record.findings)} proposals</figcaption></figure>')
    (output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>ToothPic proposals</title>'
        '<style>body{font:16px sans-serif}main{display:flex;flex-wrap:wrap}'
        'figure{width:260px;margin:8px}img{width:100%;height:190px;object-fit:contain}</style>'
        '<h1>Teacher proposals</h1><p>Review each box before use.</p><main>'
        + "".join(cards) + "</main>\n", encoding="utf-8",
    )
