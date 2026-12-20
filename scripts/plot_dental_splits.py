"""Plot the source-holdout and pooled dental splits from aggregate results."""

import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

from build_dental_registry import render_chart_png
from build_dental_splits import SPLITS, TARGETS

COLORS = {"train": "#2563eb", "valid": "#b45309", "test": "#0f766e"}
NAMES = {"calculus": "Calculus", "caries": "Caries", "hypodontia": "Hypodontia / missing tooth",
         "mouth_ulcer": "Mouth ulcer", "tooth_discoloration": "Tooth discoloration",
         "gingivitis": "Gingivitis", "plaque": "Plaque"}


def plot(previous, pooled, path):
    width, left, span = 1260, 320, 760
    rows = [
        ("Source holdouts", [previous["splits"][s]["source_positive"]["families"] for s in SPLITS]),
        ("Pooled 80/10/10", [pooled["splits"][s]["families"] for s in SPLITS]),
    ]
    classes = [(NAMES[t], [pooled["splits"][s]["class_families"].get(t, 0) for s in SPLITS])
               for t in TARGETS]
    height = 235 + 52 * len(classes) + 85
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        '<g font-family="Arial, sans-serif" fill="#172033">',
        '<text x="26" y="38" font-size="26" font-weight="bold">Dental photo splits</text>',
        '<text x="26" y="65" font-size="15">Share of source-positive photo groups in each split</text>',
    ]
    for i, s in enumerate(SPLITS):
        x = 26 + i * 155
        parts.append(f'<rect x="{x}" y="84" width="17" height="17" rx="2" fill="{COLORS[s]}"/>')
        parts.append(f'<text x="{x + 25}" y="98" font-size="14">{s.title()}</text>')

    def bar(label, counts, y):
        total = sum(counts)
        parts.append(f'<text x="26" y="{y + 23}" font-size="16">{escape(label)}</text>')
        x = float(left)
        for s, count in zip(SPLITS, counts):
            if not count:
                continue
            length = span * count / total
            parts.append(f'<rect x="{x:.2f}" y="{y}" width="{length:.2f}" height="32" fill="{COLORS[s]}"/>')
            if length >= 48:
                parts.append(f'<text x="{x + length / 2:.2f}" y="{y + 21}" font-size="14" fill="#ffffff" '
                             f'text-anchor="middle">{100 * count / total:.1f}%</text>')
            x += length
        parts.append(f'<text x="{left + span + 14}" y="{y + 22}" font-size="14" font-weight="bold">n={total:,}</text>')

    for i, (label, counts) in enumerate(rows):
        bar(label, counts, 119 + i * 48)
    parts.append('<text x="26" y="224" font-size="18" font-weight="bold">Pooled split by finding</text>')
    for i, (label, counts) in enumerate(classes):
        bar(label, counts, 244 + i * 52)
    parts.append(f'<text x="26" y="{height - 39}" font-size="13" fill="#475569">A photo can appear in multiple finding rows. '
                 'Known copies stay together.</text>')
    parts.append(f'<text x="26" y="{height - 18}" font-size="13" fill="#475569">Pooled training can include original source test photos. '
                 'Keep the source-holdout version for independent source tests.</text>')
    parts.append("</g></svg>")
    svg = "\n".join(parts) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(svg, encoding="utf-8")
    render_chart_png(path.with_suffix(".png"), svg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=Path("ml/results/dental_family_v2/summary.json"))
    parser.add_argument("--pooled", type=Path, default=Path("ml/results/dental_family_v3/summary.json"))
    parser.add_argument("--output", type=Path, default=Path("docs/figures/dental_split_comparison.svg"))
    args = parser.parse_args()
    plot(json.loads(args.previous.read_text(encoding="utf-8")),
         json.loads(args.pooled.read_text(encoding="utf-8")), args.output)


if __name__ == "__main__":
    main()
