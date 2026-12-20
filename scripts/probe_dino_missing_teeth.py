"""Explore visible tooth-gap proposals on labelled school photos."""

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

PROMPTS = {"missing": "missing tooth .", "gap": "gap between teeth ."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=ROOT / "data/dataset.zip")
    p.add_argument("--full", type=Path, default=ROOT / "data/annotations/school_teacher_full_v1")
    p.add_argument("--output", type=Path, default=ROOT / "data/annotations/dino_missing_teeth_probe_v1")
    p.add_argument("--per-class", type=int, default=30)
    p.add_argument("--device", default="0")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    if args.per_class < 1 or not args.output.resolve().is_relative_to((ROOT / "data").resolve()):
        p.error("Use a positive sample size and an output under data/")
    with run_lock(args.output), ImageStore(args.input) as store:
        full = read_json(args.full / "manifest.json")
        sha = digest_file(args.input)
        if sha != read_json(args.full / "run.json")["input_sha256"]:
            raise ValueError("Archive differs from the school run")
        rng = random.Random(42)
        sample = []
        for label in ("hypodontia", "normal"):
            pool = [r for r in full if r["original_label"] == label]
            sample.extend(rng.sample(pool, min(args.per_class, len(pool))))
        sample.sort(key=lambda r: r["relative_path"])
        prepare_run(args.output, sample, {"input_sha256": sha, "seed": 42, "per_class": args.per_class,
                    "prompts": PROMPTS, "device": args.device,
                    "script_sha256": digest_file(Path(__file__))}, args.resume)
        if args.report:
            report(args.output, sample, store)
            return
        os.environ["HF_HUB_OFFLINE"] = "1"
        from aidl_ml.annotation.grounding_dino import GroundingDinoTeacher
        from aidl_ml.annotation.prompts import read_yaml
        config = read_yaml(ROOT / "ml/configs/annotation/grounding_dino.yaml")
        config.update(local_files_only=True, cache_dir=str(ROOT / "ml/artifacts/huggingface/hub"),
                      box_threshold=0.20, text_threshold=0.20,
                      device=f"cuda:{args.device}" if args.device.isdigit() else args.device)
        teacher = None
        def predict(image):
            nonlocal teacher
            if teacher is None:
                teacher = GroundingDinoTeacher(config)
            result = {}
            for name, query in PROMPTS.items():
                boxes = []
                for b in teacher.predict([image], query)[0]:
                    box = clip_xyxy(b.box, *image.size)
                    if box and b.confidence is not None:
                        boxes.append({"box": box, "score": b.confidence, "phrase": b.phrase})
                result[name] = boxes
            return result
        run_stage(args.output, "dino", sample, store, {"model": config, "prompts": PROMPTS},
                  predict, lambda e: False, retries=0, resume=args.resume)


def report(output, sample, store):
    from collections import Counter
    rows = read_stream(output, "dino", sample)
    if len(rows) != len(sample):
        raise ValueError("Inference is incomplete")
    folder = output / "review"
    if folder.exists():
        raise ValueError("Review already exists")
    folder.mkdir()
    counts = {}
    for r, row in zip(sample, rows, strict=True):
        for prompt, boxes in row["result"].items():
            for floor in (0.20, 0.30, 0.40):
                c = counts.setdefault(r["original_label"], {}).setdefault(prompt, {}).setdefault(str(floor), Counter())
                c["images"] += 1
                c["with_boxes"] += any(b["score"] >= floor for b in boxes)
                c["boxes"] += sum(b["score"] >= floor for b in boxes)
    atomic_bytes(folder / "metrics.json", encoded({"counts": counts, "note": "Image-label agreement only."}))
    links = []
    for start in range(0, len(sample), 6):
        with Image.new("RGB", (1200, 660), "#20252b") as sheet:
            draw = ImageDraw.Draw(sheet)
            for j, (r, row) in enumerate(zip(sample[start:start+6], rows[start:start+6], strict=True)):
                x, y = j % 2 * 600, j // 2 * 220
                draw.text((x+4, y+3), f"{start+j+1} | {r['original_label']}", fill="white")
                with store.image(r["relative_path"]) as image:
                    for side, prompt in enumerate(("source", "missing", "gap")):
                        with ImageOps.contain(image, (196, 185)) as thumb:
                            if prompt != "source":
                                pen = ImageDraw.Draw(thumb)
                                sx, sy = thumb.width/image.width, thumb.height/image.height
                                for b in sorted(row["result"][prompt], key=lambda b: -b["score"])[:4]:
                                    if b["score"] >= 0.3:
                                        a, v, z, w = b["box"]
                                        pen.rectangle((a*sx, v*sy, z*sx, w*sy), outline="lime", width=2)
                            sheet.paste(thumb, (x+side*200+(200-thumb.width)//2, y+21+(185-thumb.height)//2))
                        draw.text((x+side*200+4, y+207), prompt, fill="white")
            name = f"sheet_{start//6+1:03d}.jpg"
            sheet.save(folder / name, quality=90)
            links.append(f'<p><img width="100%" src="{name}"></p>')
    (folder / "index.html").write_text('<!doctype html><meta charset="utf-8"><h1>Gap proposals at 0.30</h1>'
                                      + "".join(links), encoding="utf-8")


if __name__ == "__main__":
    main()
