"""Render original and temporary rectified previews for padded-match review."""

import argparse
import io
import json
from contextlib import ExitStack
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from aidl_ml.datasets.manifest import ImageStore
from audit_dental_dataset_health import ROOT
from audit_dental_pixel_quality import font, jsonl, write_json
from audit_padded_photo_links import view, orient
from match_dental_photo_families import file_hash


def render(root, audit, output, limit):
    if output.exists():
        raise FileExistsError(output)
    import hashlib
    import numpy as np
    pairs = list(jsonl(audit / "pairs.jsonl"))
    pairs.sort(key=lambda p: (p["split_a"] == p["split_b"], -p["transfer"]["correlation"], p["a"], p["b"]))
    selected = pairs[:limit]
    rows = {r["image_id"]: r for split in ("train", "valid", "test") for r in jsonl(root / f"{split}.jsonl")}
    output.mkdir(parents=True)
    write_json(output / "sample.json", {"pairs_sha256": file_hash(audit / "pairs.jsonl"), "pairs": selected})
    with ExitStack() as stack:
        stores = {}
        for start in range(0, len(selected), 4):
            page = Image.new("RGB", (1440, 1120), "#17283b")
            d = ImageDraw.Draw(page)
            d.text((12, 8), "Originals and rectified matching previews", font=font(22, True), fill="white")
            for j, pair in enumerate(selected[start:start + 4]):
                y = 40 + j * 265
                for col, key in enumerate(("a", "b")):
                    row = rows[pair[key]]
                    ref = row["image_ref"]
                    if ref["path"] not in stores:
                        stores[ref["path"]] = stack.enter_context(ImageStore(Path(ref["path"])))
                    with stores[ref["path"]].open(ref["member"]) as stream:
                        raw = stream.read()
                    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                        raise ValueError("Source hash mismatch")
                    with Image.open(io.BytesIO(raw)) as im:
                        original = im.convert("RGB")
                    preview = view(raw, pair["kind_" + key])
                    if key == "b":
                        preview = orient(preview, pair["orientation_b"])
                    preview = Image.fromarray(np.asarray(preview))
                    for k, im in enumerate((original, preview)):
                        x = (col * 2 + k) * 360
                        thumb = ImageOps.contain(im, (350, 235))
                        page.paste(thumb, (x + (360 - thumb.width) // 2, y + (235 - thumb.height) // 2))
                    d.text((col * 720 + 5, y + 237),
                           f"{row['split']} | {row['primary_source']} | {row['split_group_id'][-8:]}",
                           font=font(16), fill="white")
                d.text((12, y + 237), f"{start + j + 1:02}  {pair['split_a']} | {pair['kind_a'] or 'original'}",
                       font=font(14, True), fill="#ffd747")
            page.save(output / f"sheet_{start // 4 + 1:02}.jpg", quality=92)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int, default=32)
    args = p.parse_args()
    render(args.root, args.audit, args.output, args.limit)


if __name__ == "__main__":
    main()
