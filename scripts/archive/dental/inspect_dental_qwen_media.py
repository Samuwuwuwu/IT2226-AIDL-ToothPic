"""Make local contact sheets for a stratified visual audit of Qwen media flags."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from aidl_ml.datasets.manifest import ImageStore


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    predictions = [json.loads(l) for l in Path("data/audits/dental_qwen_families_v1/qwen.jsonl").open(encoding="utf8")
                   if l.endswith("\n")]
    buckets = defaultdict(lambda: defaultdict(list))
    for r in predictions:
        buckets[r["prediction"]["status"]][r["sources"][0]].append(r)
    chosen = []
    for status, count in (("limited", 48), ("usable", 24), ("unusable", 12), ("uncertain", 4)):
        groups = list(buckets[status].values())
        for group in groups:
            group.sort(key=lambda r: hashlib.sha256(("42:" + r["id"]).encode()).digest())
        groups.sort(key=lambda g: g[0]["sources"][0])
        selected = [g[i] for i in range(max(map(len, groups), default=0)) for g in groups if i < len(g)][:count]
        chosen.extend(selected)
    ids = {r["id"] for r in chosen}
    refs = {}
    with Path("data/curated/dental_registry_v1/manifest.jsonl").open(encoding="utf8") as stream:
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
            for j, r in enumerate(chosen[start:start + 12]):
                ref = refs[r["id"]]
                if ref["path"] not in stores:
                    stores[ref["path"]] = stack.enter_context(ImageStore(Path(ref["path"])))
                with stores[ref["path"]].image(ref["member"]) as im:
                    thumb = ImageOps.contain(im, (390, 215))
                x, y = (j % 3) * 400, (j // 3) * 255
                sheet.paste(thumb, (x + (395 - thumb.width) // 2, y + (218 - thumb.height) // 2))
                q = r["prediction"]
                draw.text((x + 5, y + 219), f'{start+j+1}: {q["status"]} | {r["sources"][0]}', font=font, fill="white")
                draw.text((x + 5, y + 236), ", ".join(q["issues"])[:48], font=font, fill="#fbbf24")
            sheet.save(args.output / f"sheet_{start//12+1:02}.jpg", quality=93)
    (args.output / "sample.json").write_text(json.dumps(chosen, indent=2), encoding="utf8")
    print("Sample", len(chosen), "of", len(predictions), Counter(r["prediction"]["status"] for r in chosen))


if __name__ == "__main__":
    main()
