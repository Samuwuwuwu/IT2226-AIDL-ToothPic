"""Render local box overlays for the dataset-health audit's geometry sample."""

import argparse
import hashlib
import io
import json
from contextlib import ExitStack
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from aidl_ml.datasets.manifest import ImageStore
from audit_dental_dataset_health import OUTPUT, ROOT
from audit_dental_pixel_quality import font, jsonl
from audit_roboflow_candidates import CLASSES

COLORS = ("#26d978", "#32c5ff", "#fc59a2", "#ffd747", "#c291ff", "#ff824d", "#b1ef5b")


def render(root, audit, output):
    if output.exists():
        raise FileExistsError(output)
    samples = json.loads((audit / "sample.json").read_text(encoding="utf8"))["samples"]
    selected = [s for s in samples if s["category"] in {"box_disagreement", "large_box"}]
    rows = {r["image_id"]: r for split in ("train", "valid", "test") for r in jsonl(root / f"{split}.jsonl")}
    output.mkdir(parents=True)
    with ExitStack() as stack:
        stores = {}
        for start in range(0, len(selected), 6):
            page = Image.new("RGB", (1440, 1000), "#17283b")
            draw = ImageDraw.Draw(page)
            draw.text((12, 8), "Source boxes and related evidence", font=font(22, True), fill="white")
            for j, sample in enumerate(selected[start:start + 6]):
                row = rows[sample["image_id"]]
                ref = row["image_ref"]
                if ref["path"] not in stores:
                    stores[ref["path"]] = stack.enter_context(ImageStore(Path(ref["path"])))
                with stores[ref["path"]].open(ref["member"]) as stream:
                    raw = stream.read()
                if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                    raise ValueError("Image hash mismatch")
                with Image.open(io.BytesIO(raw)) as image:
                    image = image.convert("RGB")
                w, h = image.size
                d = ImageDraw.Draw(image)
                thickness = max(2, round(max(w, h) / 200))
                for a in row["annotations"]:
                    color = COLORS[CLASSES.index(a["target"])]
                    box = tuple(v * (w if i % 2 == 0 else h) for i, v in enumerate(a["box"]))
                    d.rectangle(box, outline=color, width=thickness)
                    if sample["category"] == "box_disagreement":
                        for other in a.get("related_evidence", []):
                            if "box" in other:
                                box = tuple(v * (w if i % 2 == 0 else h) for i, v in enumerate(other["box"]))
                                d.rectangle(box, outline="#ffffff", width=max(1, thickness // 2))
                x, y = (j % 3) * 480, 40 + (j // 3) * 470
                thumb = ImageOps.contain(image, (468, 410))
                page.paste(thumb, (x + (480 - thumb.width) // 2, y + (410 - thumb.height) // 2))
                draw.text((x + 6, y + 412), f"{start + j + 1:02} {sample['category']}", font=font(17), fill="white")
                targets = sorted({a["target"] for a in row["annotations"]})
                draw.text((x + 6, y + 435), ", ".join(targets)[:56], font=font(14), fill="#b9c9dd")
            page.save(output / f"sheet_{start // 6 + 1:02}.jpg", quality=92)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--audit", type=Path, default=OUTPUT)
    p.add_argument("--output", type=Path, default=Path("data/audits/dental_health_box_overlays_v1"))
    args = p.parse_args()
    render(args.root, args.audit, args.output)


if __name__ == "__main__":
    main()
