"""Summarize the recorded visual screening flags for a source sample."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def plot(triage, output, summary):
    flags = list(triage["flags"])
    sources = list(triage["observations"])
    count = triage["selection"]["per_primary_source"]
    groups = {}
    for source, observed in triage["observations"].items():
        if any(int(i) < 1 or int(i) > count for items in observed.values() for i in items):
            raise ValueError("Invalid sample index")
        groups[source] = {flag: len(set(observed.get(flag, []))) for flag in flags}
        groups[source]["any_flag"] = len({i for items in observed.values() for i in items})
    totals = {key: sum(group[key] for group in groups.values()) for key in flags + ["any_flag"]}
    report = {"sample_images": len(sources) * count, "per_source": groups, "totals": totals,
              "basis": triage["basis"], "flags": triage["flags"]}
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    image = Image.new("RGB", (1250, 850), "#f1f5f9")
    draw = ImageDraw.Draw(image)

    def text(x, y, value, size=16, color="#253449", anchor=None):
        try:
            font = ImageFont.truetype("segoeui.ttf", size)
        except OSError:
            font = ImageFont.load_default(size=size)
        draw.text((x, y), value, font=font, fill=color, anchor=anchor)

    text(28, 16, "Visual screening by source", 30)
    text(30, 57, f"{len(sources)} sources, {count} photos each | flags can overlap", 17, "#526176")
    labels = ("Render", "Text / collage", "Poor detail", "No teeth", "No oral scene", "Any flag")
    for j, label in enumerate(labels):
        text(285 + j * 155 + 72, 108, label, 16, anchor="mm")
    for i, source in enumerate(sources):
        y = 132 + i * 49
        text(28, y + 18, source, 17, anchor="lm")
        for j, key in enumerate(flags + ["any_flag"]):
            n = groups[source][key]
            x = 285 + j * 155
            ratio = n / count
            color = tuple(round(a + (b - a) * ratio) for a, b in zip((228, 237, 247), (30, 78, 148)))
            draw.rounded_rectangle((x + 3, y, x + 145, y + 37), 5, fill=color)
            text(x + 74, y + 18, f"{n}/{count}", 16, "white" if ratio > .55 else "#253449", "mm")
    text(30, 790, "Subjective thumbnail screening. No teeth can be appropriate for oral soft-tissue images.",
         16, "#526176")
    text(30, 815, "Unflagged images may still have issues. Samples are balanced by source, not dataset prevalence.",
         15, "#526176")
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--triage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    plot(json.loads(args.triage.read_text(encoding="utf8")), args.output, args.summary)
