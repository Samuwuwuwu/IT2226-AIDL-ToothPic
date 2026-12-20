"""Compare independent Grounding DINO queries with saved ToothVLM proposals."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))
from aidl_ml.annotation.pseudo_labels import iou
from aidl_ml.annotation.schemas import clip_xyxy
from aidl_ml.annotation.teacher_run import (
    atomic_bytes, digest_file, encoded, prepare_run, read_json, read_stream, run_lock, run_stage,
)
from aidl_ml.datasets.manifest import ImageStore

DIRECT = {"caries": "dental caries .", "calculus": "dental calculus .",
          "mouth_ulcer": "oral ulcer .", "tooth_discoloration": "tooth discoloration ."}
VISUAL = {"caries": "a dark cavity on a tooth .",
          "calculus": "yellow hard deposits along the gumline on a tooth .",
          "mouth_ulcer": "a small pale sore on the inner lip or cheek or tongue .",
          "tooth_discoloration": "a tooth with a brown or yellow discolored surface ."}


def sample_manifest(rows, per_class, seed):
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["relative_path"]):
        groups[row["original_label"]].append(row)
    rng = random.Random(seed)
    selected = []
    for label, group in sorted(groups.items()):
        if len(group) < per_class:
            raise ValueError(f"Insufficient images for {label}")
        selected.extend(rng.sample(group, per_class))
    return sorted(selected, key=lambda r: r["relative_path"])


def matches(a, b, threshold):
    pairs = sorted((-iou(x["box"], y["box"]), i, j) for i, x in enumerate(a) for j, y in enumerate(b)
                   if iou(x["box"], y["box"]) >= threshold)
    used_a, used_b = set(), set()
    for _, i, j in pairs:
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
    return len(used_a)


def run(args, manifest, store, identity):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("HF_MODULES_CACHE", str(ROOT / "ml/artifacts/huggingface/modules"))
    from aidl_ml.annotation.grounding_dino import GroundingDinoTeacher
    from aidl_ml.annotation.prompts import read_yaml
    config = read_yaml(ROOT / "ml/configs/annotation/grounding_dino.yaml")
    config.update(local_files_only=True, cache_dir=str(ROOT / "ml/artifacts/huggingface/hub"),
                  box_threshold=0.20, text_threshold=0.20,
                  device=f"cuda:{args.device}" if args.device.isdigit() else args.device)
    meta = {"model_config": config, "direct": DIRECT, "visual": VISUAL,
            "assignment": "query class, unverified", "nms_iou": 0.5,
            "implementation_sha256": digest_file(Path(__file__))}
    teacher = None

    def predict(image):
        nonlocal teacher
        if teacher is None:
            teacher = GroundingDinoTeacher(config)
        result = {}
        for style, prompts in (("direct", DIRECT), ("visual", VISUAL)):
            result[style] = {}
            for label, prompt in prompts.items():
                boxes = []
                for p in teacher.predict([image], prompt)[0]:
                    box = clip_xyxy(p.box, *image.size)
                    if box and p.confidence is not None:
                        boxes.append({"box": box, "score": p.confidence, "phrase": p.phrase,
                                      "canonical_class": label})
                # Preserve all postprocessor proposals. NMS is applied only during comparison.
                result[style][label] = boxes
        return result

    run_stage(args.output, "dino", manifest, store, meta, predict, lambda e: False,
              retries=0, resume=args.resume)


def nms(boxes, threshold=0.5):
    kept = []
    for b in sorted(boxes, key=lambda b: -b["score"]):
        if all(iou(b["box"], k["box"]) <= threshold for k in kept):
            kept.append(b)
    return kept


def report(args, manifest, store):
    full = args.full
    dino = read_stream(args.output, "dino", manifest)
    if len(dino) != len(manifest):
        raise ValueError("DINO run is incomplete")
    selected = {r["image_id"] for r in manifest}
    baseline = {}
    with (full / "toothvlm.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["image_id"] in selected:
                baseline[row["image_id"]] = row["result"]
    if set(baseline) != selected:
        raise ValueError("Missing ToothVLM results")
    output = args.output / "review_v2"
    if output.exists():
        raise ValueError("Review output exists. Use a new run directory for a new report.")
    output.mkdir()
    (output / "images").mkdir()
    metrics = {}
    cards = []
    for r, d in zip(manifest, dino, strict=True):
        if d["sha256"] != r["sha256"]:
            raise ValueError("Image hash mismatch")
        tooth = baseline[r["image_id"]]
        per_image = {}
        for c in DIRECT:
            t = nms([b for b in tooth if b["canonical_class"] == c and b["score"] >= 0.4])
            for style in ("direct", "visual"):
                for floor in (0.20, 0.30, 0.40):
                    ds = nms([b for b in d["result"][style][c] if b["score"] >= floor])
                    key = f"{c}/{style}/{floor:.2f}"
                    m = metrics.setdefault(key, Counter())
                    hit = matches(ds, t, 0.5)
                    m.update(images=1, dino_boxes=len(ds), tooth_boxes=len(t), matched=hit,
                             dino_unmatched=len(ds)-hit, tooth_unmatched=len(t)-hit,
                             dino_images=int(bool(ds)), tooth_images=int(bool(t)))
                    if r["original_label"] == c:
                        m["source_label_images"] += 1
                        m["dino_source_label_hits"] += bool(ds)
                        m["tooth_source_label_hits"] += bool(t)
                per_image[(c, style)] = nms([b for b in d["result"][style][c] if b["score"] >= 0.30])
        cards.append((r, tooth, per_image))
    atomic_bytes(output / "metrics.json", encoded({"metrics": metrics, "note":
        "Agreement is not accuracy. DINO query labels are unverified. ToothVLM at 0.40, IoU 0.50."}))
    rng = random.Random(42)
    chosen = []
    for c in sorted({r["original_label"] for r in manifest}):
        pool = [x for x in cards if x[0]["original_label"] == c]
        for x in rng.sample(pool, min(12, len(pool))):
            focus = c if c in DIRECT else max(DIRECT, key=lambda k: max(
                (b["score"] for b in x[2][(k, "visual")]), default=0))
            chosen.append((x, focus, "random"))
    for c in DIRECT:
        pool = []
        for item in cards:
            r, tooth, ds = item
            t = [b for b in tooth if b["canonical_class"] == c and b["score"] >= 0.4]
            d = ds[(c, "visual")]
            if d and not matches(d, t, 0.5):
                pool.append(item)
        chosen.extend((x, c, "DINO only") for x in rng.sample(pool, min(10, len(pool))))
    links = []
    for page in range(0, len(chosen), 8):
        sheet = Image.new("RGB", (1200, 4 * 220), "#20252b")
        draw = ImageDraw.Draw(sheet)
        for j, ((r, tooth, ds), c, group) in enumerate(chosen[page:page+8]):
            x, y = (j % 2) * 600, (j // 2) * 220
            draw.text((x+4, y+3), f"{page+j+1} {c} | {group} | {r['original_label']}", fill="white")
            with store.image(r["relative_path"]) as image:
                for side, boxes in enumerate(([], [b for b in tooth if b["canonical_class"] == c
                                                   and b["score"] >= 0.4], ds[(c, "visual")])):
                    with ImageOps.contain(image, (196, 190)) as thumb:
                        d = ImageDraw.Draw(thumb)
                        sx, sy = thumb.width / image.width, thumb.height / image.height
                        for b in sorted(boxes, key=lambda b: -b["score"])[:4]:
                            a, v, z, w = b["box"]
                            d.rectangle((a*sx, v*sy, z*sx, w*sy), outline="lime", width=2)
                        sheet.paste(thumb, (x+side*200+(200-thumb.width)//2, y+21+(190-thumb.height)//2))
                    draw.text((x+side*200+5, y+207), ("Source", "ToothVLM", "DINO visual")[side], fill="white")
        name = f"sheet_{page//8+1:03d}.jpg"
        sheet.save(output / "images" / name, quality=90)
        links.append(f'<p><a href="images/{name}"><img width="100%" src="images/{name}"></a></p>')
    (output / "index.html").write_text('<!doctype html><meta charset="utf-8"><h1>DINO comparison</h1>'
                                     + "".join(links), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", type=Path, default=ROOT / "data/annotations/school_teacher_full_v1")
    p.add_argument("--input", type=Path, default=ROOT / "data/dataset.zip")
    p.add_argument("--output", type=Path, default=ROOT / "data/annotations/school_dino_comparison_v2")
    p.add_argument("--per-class", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    if args.per_class < 1 or not args.output.resolve().is_relative_to((ROOT / "data").resolve()):
        p.error("Use a positive sample size and an output under data/")
    with run_lock(args.output), ImageStore(args.input) as store:
        rows = read_json(args.full / "manifest.json")
        if digest_file(args.input) != read_json(args.full / "run.json")["input_sha256"]:
            raise ValueError("Archive differs from the full run")
        manifest = sample_manifest(rows, args.per_class, args.seed)
        identity = {"input_sha256": digest_file(args.input), "toothvlm_sha256": digest_file(args.full / "toothvlm.jsonl"),
                    "per_class": args.per_class, "seed": args.seed}
        prepare_run(args.output, manifest, identity, args.resume)
        if args.report:
            report(args, manifest, store)
        else:
            run(args, manifest, store, identity)


if __name__ == "__main__":
    main()
