"""Build source-stratified media sheets and show all fixed-threshold detections."""

import argparse
import hashlib
import html
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


def rank(value, seed):
    return hashlib.sha256(f"{seed}:{value}".encode()).digest()


def font(size):
    for name in ("segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def thumbnail(path, size):
    with Image.open(path) as image:
        return ImageOps.contain(ImageOps.exif_transpose(image).convert("RGB"), size)


def gallery(output, sources):
    names = ["all_boxes_1", "all_boxes_2", *sorted(sources)]
    figures = "".join(f'<figure><a href="{html.escape(name)}.jpg"><img loading="lazy" '
                      f'src="{html.escape(name)}.jpg"></a><figcaption>{html.escape(name)}</figcaption></figure>'
                      for name in names)
    (output / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>Media audit</title>'
        '<style>body{font:16px system-ui}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr))}'
        'img{width:100%}figure{margin:10px}</style><h1>Detection media audit</h1>'
        '<p>Source sheets contain 12 deterministic train/validation samples each. The first two sheets '
        'show all predictions at 0.25 on selected multi-box validation photos.</p>'
        f'<main>{figures}</main>', encoding="utf8")


def build(data, predictions, output, per_source, seed):
    if per_source < 1:
        raise ValueError("Sample size must be positive")
    provenance = json.loads((data / "provenance.json").read_text(encoding="utf8"))
    groups = defaultdict(list)
    for split in ("train", "valid"):
        for line in (data / f"{split}.txt").read_text(encoding="utf8").splitlines():
            path = Path(line)
            if not line:
                continue
            row = provenance[path.stem]
            if row["split"] != split:
                raise ValueError("Unexpected split")
            groups[row["sources"][0]].append({"id": path.stem, "path": str(path), "split": split})
    output.mkdir(parents=True, exist_ok=False)
    sample, population = {}, {}
    for source, items in sorted(groups.items()):
        selected = sorted(items, key=lambda x: rank(x["id"], seed))[:per_source]
        sample[source] = selected
        population[source] = len(items)
        sheet = Image.new("RGB", (1200, 1135), "#182332")
        draw = ImageDraw.Draw(sheet)
        draw.text((12, 8), f"{source} | train + validation | {len(selected)} sampled of {len(items)}",
                  fill="white", font=font(20))
        for i, item in enumerate(selected):
            x, y = (i % 3) * 400, 40 + (i // 3) * 270
            img = thumbnail(item["path"], (390, 235))
            sheet.paste(img, (x + (400 - img.width) // 2, y + (235 - img.height) // 2))
            draw.text((x + 8, y + 237), f'{i + 1:02} | {item["split"]} | {item["id"][:16]}',
                      fill="#d4deeb", font=font(15))
        sheet.save(output / f"{source}.jpg", quality=92)
    (output / "sample.json").write_text(json.dumps({"seed": seed, "population": population,
        "selection": sample}, indent=2), encoding="utf8")

    paths = {item["id"]: item for items in groups.values() for item in items}
    multi = []
    counts = Counter()
    with predictions.open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            boxes = [b for b in row["boxes"] if b["score"] >= .25]
            counts[len(boxes)] += 1
            if 2 <= len(boxes) <= 6 and row["image_id"] in paths:
                multi.append((paths[row["image_id"]], boxes))
    multi.sort(key=lambda pair: rank(pair[0]["id"], seed))
    colors = {"caries": "#ffb454", "calculus": "#57d6ff", "hypodontia": "#d59bff",
              "mouth_ulcer": "#ff738a", "tooth_discoloration": "#a9e66e",
              "gingivitis": "#f4e15d", "plaque": "#5fe3bd"}
    for page in range(2):
        sheet = Image.new("RGB", (1200, 1250), "#182332")
        draw = ImageDraw.Draw(sheet)
        draw.text((12, 8), "All predictions at confidence >= 0.25 | selected multi-box validation photos",
                  fill="white", font=font(20))
        for j, (item, boxes) in enumerate(multi[page * 6:(page + 1) * 6]):
            x, y = (j % 2) * 600, 40 + (j // 2) * 400
            img = thumbnail(item["path"], (580, 345))
            overlay = ImageDraw.Draw(img)
            for box in boxes:
                x1, y1, x2, y2 = [v * (img.width if k % 2 == 0 else img.height)
                                  for k, v in enumerate(box["box"])]
                color = colors[box["target"]]
                overlay.rectangle((x1, y1, x2, y2), outline=color, width=3)
                label = box["target"].replace("tooth_discoloration", "discoloration").replace("mouth_ulcer", "ulcer")
                label = f'{label} {box["score"]:.2f}'
                bounds = overlay.textbbox((0, 0), label, font=font(12))
                top = max(0, y1 - 15)
                overlay.rectangle((x1, top, x1 + bounds[2] + 3, top + 15), fill="#182332")
                overlay.text((x1 + 1, top), label, fill=color, font=font(12))
            sheet.paste(img, (x + (600 - img.width) // 2, y + (345 - img.height) // 2))
            draw.text((x + 10, y + 350), f'{item["id"][:16]} | {len(boxes)} boxes',
                      fill="#d4deeb", font=font(16))
        sheet.save(output / f"all_boxes_{page + 1}.jpg", quality=94)
    (output / "box_counts.json").write_text(json.dumps(dict(sorted(counts.items())), indent=2), encoding="utf8")
    gallery(output, groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/detection/v3_family_agreement"))
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-source", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build(args.data, args.predictions, args.output, args.per_source, args.seed)
