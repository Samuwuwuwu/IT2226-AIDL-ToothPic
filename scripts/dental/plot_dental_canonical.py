"""Plot positive-image counts and selected photo sources from the frozen export."""

import argparse
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from aidl_ml.detection import CLASSES
from aidl_ml.detection.dataset_export import OFFICIAL_ROOT, read_manifest, validate_export

SPLITS = ("train", "valid", "test")
COLORS = ("#247c86", "#e0a43b", "#6658a6")
NAMES = {"tooth_discoloration": "Tooth discoloration", "mouth_ulcer": "Mouth ulcer"}
NEW_SOURCES = {"dentalmodel_v2", "lna_v6"}


def font(size, bold=False):
    for name in (("segoeuib.ttf" if bold else "segoeui.ttf"),
                 ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def plot(root, output):
    validate_export(root, verify_images=False)
    rows = [r for r in read_manifest(root) if r["status"] == "accepted"]
    counts = Counter((split, target) for r in rows for split in (r["split"],)
                     for target in {a["target"] for a in r["annotations"]})
    sources = Counter(r["primary_source"] for r in rows)
    split_counts = Counter(r["split"] for r in rows)
    height = max(730, 230 + len(sources) * 25)
    canvas = Image.new("RGB", (1400, height), "#f3f6f8")
    draw = ImageDraw.Draw(canvas)
    title, heading, body, small = font(31, True), font(21, True), font(16), font(14)
    draw.text((32, 20), "ToothPic | frozen detection dataset", font=title, fill="#142b38")
    draw.text((32, 65), f"{len(rows):,} selected photos  |  " +
              "  /  ".join(f"{s}: {split_counts[s]:,}" for s in SPLITS), font=body, fill="#435b69")
    draw.rounded_rectangle((24, 108, 780, height - 25), 14, fill="white")
    draw.rounded_rectangle((796, 108, 1376, height - 25), 14, fill="white")
    draw.text((44, 127), "Positive images by class", font=heading, fill="#142b38")
    draw.text((44, 158), "An image can contain more than one class.", font=small, fill="#526574")
    for i, (s, color) in enumerate(zip(SPLITS, COLORS)):
        x = 44 + i * 116
        draw.rounded_rectangle((x, 190, x + 14, 204), 3, fill=color)
        draw.text((x + 21, 187), s, font=small, fill="#435b69")
    maximum = max((sum(counts[s, c] for s in SPLITS) for c in CLASSES), default=1) or 1
    for i, c in enumerate(CLASSES):
        y = 235 + i * 62
        draw.text((44, y + 3), NAMES.get(c, c.replace("_", " ").capitalize()), font=body, fill="#263d49")
        x = 225
        for s, color in zip(SPLITS, COLORS):
            width = round(450 * counts[s, c] / maximum)
            if width:
                draw.rectangle((x, y, x + width, y + 25), fill=color)
                x += width
        draw.text((x + 8, y + 3), f"{sum(counts[s, c] for s in SPLITS):,}", font=small, fill="#263d49")
        draw.text((225, y + 29), " / ".join(f"{counts[s, c]:,}" for s in SPLITS),
                  font=small, fill="#526574")
    draw.text((816, 127), "Selected photo sources", font=heading, fill="#142b38")
    draw.text((816, 158), "One primary source per photo. New sources are teal.", font=small, fill="#526574")
    max_source = max(sources.values(), default=1) or 1
    for i, (source, count) in enumerate(sources.most_common()):
        y = 194 + i * 25
        draw.text((816, y), source, font=small, fill="#263d49")
        width = round(190 * count / max_source)
        draw.rectangle((1058, y + 2, 1058 + width, y + 15),
                       fill="#247c86" if source in NEW_SOURCES else "#a3b5c0")
        draw.text((1064 + width, y), f"{count:,}", font=small, fill="#263d49")
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OFFICIAL_ROOT)
    parser.add_argument("--output", type=Path, default=Path("ml/results/dental_canonical_distribution.png"))
    args = parser.parse_args()
    plot(args.root, args.output)
