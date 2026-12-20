"""Create a local validation gallery of matches and apparent errors."""

import argparse
import hashlib
import html
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from aidl_ml.detection import CLASSES
from aidl_ml.detection.train import digest


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda box: (box[2] - box[0]) * (box[3] - box[1])
    return intersection / max(1e-12, area(a) + area(b) - intersection)


def reference(path):
    result = []
    for line in path.read_text(encoding="utf8").splitlines():
        cls, x, y, w, h = map(float, line.split())
        result.append((int(cls), (x - w / 2, y - h / 2, x + w / 2, y + h / 2)))
    return result


def create(checkpoint, root, output, limit, device, seed):
    from ultralytics import YOLO

    output.mkdir(parents=True, exist_ok=False)
    images = sorted((root / "images/valid").iterdir(),
                    key=lambda p: hashlib.sha256(f"{seed}:{p.name}".encode()).digest())
    # Include examples of each available class before filling the sample.
    labels = {p: reference(root / "labels/valid" / (p.stem + ".txt")) for p in images}
    chosen = []
    for cls in range(len(CLASSES)):
        candidates = [p for p in images if any(c == cls for c, _ in labels[p])]
        for p in candidates[:max(1, limit // len(CLASSES))]:
            if p not in chosen and len(chosen) < limit:
                chosen.append(p)
    chosen += [p for p in images if p not in chosen][:max(0, limit - len(chosen))]
    model = YOLO(str(checkpoint))
    records = []
    for path in chosen:
        result = model.predict(str(path), device=device, conf=0.25, imgsz=640, verbose=False)[0]
        predictions = list(zip(map(int, result.boxes.cls.tolist()), result.boxes.xyxyn.tolist(),
                               result.boxes.conf.tolist()))
        truth = labels[path]
        pairs = sorted(((iou(box, pred), ti, pi) for ti, (cls, box) in enumerate(truth)
                        for pi, (pc, pred, _) in enumerate(predictions) if cls == pc), reverse=True)
        matched_t, matched_p = set(), set()
        for overlap, ti, pi in pairs:
            if overlap >= 0.5 and ti not in matched_t and pi not in matched_p:
                matched_t.add(ti)
                matched_p.add(pi)
        with Image.open(path) as image:
            image = image.convert("RGB")
        draw = ImageDraw.Draw(image)
        width, height = image.size
        for cls, box in truth:
            xy = (box[0] * width, box[1] * height, box[2] * width, box[3] * height)
            draw.rectangle(xy, outline="#29df65", width=2)
        for cls, box, score in predictions:
            xy = (box[0] * width, box[1] * height, box[2] * width, box[3] * height)
            draw.rectangle(xy, outline="#ff9b24", width=2)
            draw.text((xy[0], xy[1]), f"{CLASSES[cls]} {score:.2f}", fill="#ff9b24", stroke_width=1, stroke_fill="black")
        image.thumbnail((720, 540))
        image.save(output / (path.stem + ".jpg"), quality=88)
        records.append({"id": path.stem, "unmatched_reference": len(truth) - len(matched_t),
                        "unmatched_prediction": len(predictions) - len(matched_p)})
    records.sort(key=lambda r: -(r["unmatched_reference"] + r["unmatched_prediction"]))
    for offset in range(0, len(records), 12):
        sheet = Image.new("RGB", (4 * 280, 3 * 230), "#202020")
        draw = ImageDraw.Draw(sheet)
        for index, record in enumerate(records[offset:offset + 12]):
            x, y = (index % 4) * 280, (index // 4) * 230
            with Image.open(output / (record["id"] + ".jpg")) as image:
                thumb = ImageOps.contain(image, (276, 208))
                sheet.paste(thumb, (x + (280 - thumb.width) // 2, y))
            draw.text((x + 4, y + 209), f'{offset + index + 1}  ref {record["unmatched_reference"]}  pred {record["unmatched_prediction"]}', fill="white")
        sheet.save(output / f"sheet_{offset // 12 + 1:02d}.jpg", quality=88)
    cards = "".join(f'<figure><img loading="lazy" src="{html.escape(r["id"])}.jpg">'
                    f'<figcaption>{html.escape(r["id"][:16])} | unmatched reference {r["unmatched_reference"]}'
                    f' | unmatched prediction {r["unmatched_prediction"]}</figcaption></figure>' for r in records)
    (output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Validation review</title>'
        '<style>body{font:14px sans-serif}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}'
        'figure{margin:8px}img{width:100%}</style><h1>Validation review</h1>'
        '<p>Green: reference. Orange: prediction. Unmatched predictions may be unannotated findings.</p>'
        f'<main>{cards}</main>', encoding="utf8")
    (output / "cases.json").write_text(json.dumps(records, indent=2), encoding="utf8")
    (output / "review.json").write_text(json.dumps({"checkpoint_sha256": digest(checkpoint),
        "split": "val", "seed": seed, "limit": limit, "confidence": 0.25,
        "iou_match": 0.5, "imgsz": 640, "device": device}, indent=2), encoding="utf8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path("data/detection/v3_source"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int, default=48)
    p.add_argument("--device", default="0")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    create(args.checkpoint, args.root, args.output, args.limit, args.device, args.seed)


if __name__ == "__main__":
    main()
