"""Run one Grounding DINO discoloration query on the full school archive."""

import argparse
import json
import os
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))
from aidl_ml.annotation.schemas import clip_xyxy
from aidl_ml.annotation.teacher_run import (
    atomic_bytes, digest_file, encoded, prepare_run, read_json, read_stream, run_lock, run_stage,
)
from aidl_ml.datasets.manifest import ImageStore
from compare_school_dino import VISUAL, matches, nms

PROMPT = "tooth discoloration ."


def predict(args, manifest, store):
    os.environ["HF_HUB_OFFLINE"] = "1"
    from aidl_ml.annotation.grounding_dino import GroundingDinoTeacher
    from aidl_ml.annotation.prompts import read_yaml
    config = read_yaml(ROOT / "ml/configs/annotation/grounding_dino.yaml")
    config.update(local_files_only=True, cache_dir=str(ROOT / "ml/artifacts/huggingface/hub"),
                  box_threshold=0.20, text_threshold=0.20,
                  device=f"cuda:{args.device}" if args.device.isdigit() else args.device)
    metadata = {"config": config, "prompt": PROMPT, "implementation_sha256": digest_file(Path(__file__)),
                "class": "tooth_discoloration", "class_assignment": "unverified query"}
    teacher = None
    def infer(image):
        nonlocal teacher
        if teacher is None:
            teacher = GroundingDinoTeacher(config)
        boxes = []
        for p in teacher.predict([image], PROMPT)[0]:
            box = clip_xyxy(p.box, *image.size)
            if box and p.confidence is not None:
                boxes.append({"box": box, "score": p.confidence, "phrase": p.phrase,
                              "canonical_class": "tooth_discoloration"})
        return boxes
    run_stage(args.output, "dino", manifest, store, metadata, infer, lambda e: False,
              retries=0, resume=args.resume)


def report(args, manifest, store):
    rows = read_stream(args.output, "dino", manifest)
    if len(rows) != len(manifest):
        raise ValueError("DINO results are incomplete")
    with (args.full / "toothvlm.jsonl").open(encoding="utf-8") as f:
        tooth = {r["image_id"]: r["result"] for r in map(json.loads, f)}
    cases = []
    for r, row in zip(manifest, rows, strict=True):
        ds = nms(row["result"])
        ts = nms([b for b in tooth[r["image_id"]] if b["canonical_class"] == "tooth_discoloration"
                  and b["score"] >= 0.4])
        cases.append((r, ds, ts))
    metrics = {}
    for floor in (0.20, 0.30, 0.40):
        groups = {}
        for r, ds, ts in cases:
            ds = [b for b in ds if b["score"] >= floor]
            g = groups.setdefault(r["original_label"], {"images": 0, "dino_images": 0, "tooth_images": 0,
                                  "dino_boxes": 0, "tooth_boxes": 0, "matched_iou50": 0})
            g["images"] += 1
            g["dino_images"] += bool(ds)
            g["tooth_images"] += bool(ts)
            g["dino_boxes"] += len(ds)
            g["tooth_boxes"] += len(ts)
            g["matched_iou50"] += matches(ds, ts, 0.5)
        metrics[f"{floor:.2f}"] = groups
    out = args.output / "review_v2"
    if out.exists():
        raise ValueError("Review exists. Use a fresh output directory.")
    out.mkdir()
    (out / "images").mkdir()
    atomic_bytes(out / "metrics.json", encoded({"thresholds": metrics, "note":
        "Folder agreement and teacher overlap only. No reference boxes."}))
    rng = random.Random(42)
    selected = []
    for label in sorted({r["original_label"] for r in manifest}):
        pool = [c for c in cases if c[0]["original_label"] == label]
        selected.extend((c, "random") for c in rng.sample(pool, min(80, len(pool))))
    for title, pool in (
        ("DINO without IoU match", [c for c in cases if c[1] and not matches(c[1], c[2], 0.5)]),
        ("Tooth without IoU match", [c for c in cases if c[2] and not matches(c[1], c[2], 0.5)]),
    ):
        selected.extend((c, title) for c in rng.sample(pool, min(40, len(pool))))
    links = []
    for start in range(0, len(selected), 8):
        with Image.new("RGB", (1200, 4 * 220), "#20252b") as sheet:
            draw = ImageDraw.Draw(sheet)
            for j, ((r, ds, ts), group) in enumerate(selected[start:start+8]):
                x, y = j % 2 * 600, j // 2 * 220
                draw.text((x+4, y+3), f"{start+j+1} | {r['original_label']} | {group}", fill="white")
                with store.image(r["relative_path"]) as image:
                    for side, boxes in enumerate(([], ts, [b for b in ds if b["score"] >= 0.3])):
                        with ImageOps.contain(image, (196, 190)) as thumb:
                            pen = ImageDraw.Draw(thumb)
                            sx, sy = thumb.width / image.width, thumb.height / image.height
                            for b in sorted(boxes, key=lambda b: -b["score"])[:4]:
                                a, v, z, w = b["box"]
                                pen.rectangle((a*sx, v*sy, z*sx, w*sy), outline="lime", width=2)
                            sheet.paste(thumb, (x+side*200+(200-thumb.width)//2, y+21+(190-thumb.height)//2))
                        draw.text((x+side*200+5, y+207), ("Source", "ToothVLM 0.40", "DINO 0.30")[side], fill="white")
            name = f"sheet_{start//8+1:03d}.jpg"
            sheet.save(out / "images" / name, quality=90)
            links.append(f'<p><a href="images/{name}"><img width="100%" src="images/{name}"></a></p>')
    (out / "index.html").write_text('<!doctype html><meta charset="utf-8"><h1>Discoloration comparison</h1>'
                                   + "".join(links), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=ROOT / "data/dataset.zip")
    p.add_argument("--full", type=Path, default=ROOT / "data/annotations/school_teacher_full_v1")
    p.add_argument("--output", type=Path, default=ROOT / "data/annotations/full_dino_discoloration_label_v1")
    p.add_argument("--device", default="0")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    if not args.output.resolve().is_relative_to((ROOT / "data").resolve()):
        p.error("Output must be under data/")
    with run_lock(args.output), ImageStore(args.input) as store:
        manifest = [r for r in read_json(args.full / "manifest.json")
                    if r["original_label"] == "tooth_discoloration"]
        if not manifest:
            raise ValueError("No source-labelled discoloration images found")
        sha = digest_file(args.input)
        if sha != read_json(args.full / "run.json")["input_sha256"]:
            raise ValueError("Input differs from ToothVLM run")
        prepare_run(args.output, manifest, {"input_sha256": sha, "source_label": "tooth_discoloration",
                    "scope": "all source-labelled discoloration images",
                    "toothvlm_sha256": digest_file(args.full / "toothvlm.jsonl")}, args.resume)
        if args.report:
            report(args, manifest, store)
        else:
            predict(args, manifest, store)


if __name__ == "__main__":
    main()
