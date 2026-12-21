"""Create local contact sheets for inspecting binary Qwen decisions."""

import argparse
import hashlib
import json
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from aidl_ml.datasets.manifest import ImageStore
from match_dental_photo_families import REGISTRY


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-status", type=int, default=24)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    buckets = defaultdict(list)
    with args.results.open(encoding="utf8") as stream:
        for line in stream:
            if line.endswith("\n"):
                row = json.loads(line)
                buckets[row["prediction"]["status"]].append(row)
    chosen = []
    for status in ("pass", "fail"):
        candidates = sorted(buckets[status], key=lambda r: hashlib.sha256(("42:" + r["id"]).encode()).digest())
        chosen.extend(candidates[:args.per_status])
    ids, refs = {r["id"] for r in chosen}, {}
    with REGISTRY.open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            if row["image_id"] in ids:
                refs[row["image_id"]] = row["image_ref"]
    try:
        font = ImageFont.truetype("segoeui.ttf", 15)
    except OSError:
        font = ImageFont.load_default(size=15)
    with ExitStack() as stack:
        stores = {}
        for start in range(0, len(chosen), 12):
            sheet = Image.new("RGB", (1200, 1020), "#172033")
            draw = ImageDraw.Draw(sheet)
            for j, row in enumerate(chosen[start:start + 12]):
                ref = refs[row["id"]]
                if ref["path"] not in stores:
                    stores[ref["path"]] = stack.enter_context(ImageStore(Path(ref["path"])))
                with stores[ref["path"]].image(ref["member"]) as image:
                    thumb = ImageOps.contain(image, (390, 215))
                x, y = (j % 3) * 400, (j // 3) * 255
                sheet.paste(thumb, (x + (395 - thumb.width) // 2, y + (218 - thumb.height) // 2))
                draw.text((x + 5, y + 220), f'{start+j+1}: {row["prediction"]["status"]} | {row["sources"][0]}',
                          font=font, fill="white")
                draw.text((x + 5, y + 237), row["prediction"]["reason"][:52], font=font, fill="#fbbf24")
            sheet.save(args.output / f"sheet_{start//12+1:02}.jpg", quality=93)
    (args.output / "sample.json").write_text(json.dumps(chosen, indent=2), encoding="utf8")
    print("Inspected sample prepared", {k: len(v) for k, v in buckets.items()}, "selected", len(chosen))


if __name__ == "__main__":
    main()
