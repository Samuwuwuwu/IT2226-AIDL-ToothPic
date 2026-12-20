"""Run and visually review a stratified ToothVLM pilot on the school ZIP."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import textwrap
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

from aidl_ml.dataset_screen import CANONICAL_CLASSES
from aidl_ml.datasets.manifest import ImageStore, sample_records, screen_duplicates
from create_visual_audit import contact, font
from run_dental_teachers_hibogi import NAMES, sha256, toothvlm_predictor

DEFAULT_INPUT = ROOT / "data/dataset.zip"
DEFAULT_OUTPUT = ROOT / "data/annotations/toothvlm_school_pilot_v1"
CHECKPOINT = ROOT / "ml/artifacts/teacher_checkpoints/toothvlm_dinov3.pth"
COLORS = {"caries": "#ff6868", "calculus": "#ffe04c", "mouth_ulcer": "#36dcff",
          "tooth_discoloration": "#f397ff"}
SHORT = {"caries": "CAR", "calculus": "CAL", "mouth_ulcer": "ULC", "tooth_discoloration": "DIS"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sample_school(records, per_class, seed):
    """Select the same number per image label and interleave classes for review."""
    counts = Counter(r.original_label for r in records)
    if set(counts) != set(CANONICAL_CLASSES) or min(counts.values()) < per_class:
        raise ValueError(f"Need at least {per_class} images in each school class, found {dict(counts)}")
    chosen = sample_records(records, per_class * len(CANONICAL_CLASSES), seed, stratified=True)
    groups = defaultdict(list)
    for record in chosen:
        groups[record.original_label].append(record)
    if any(len(groups[label]) != per_class for label in CANONICAL_CLASSES):
        raise ValueError("Stratified selection did not produce equal class counts")
    return [groups[label][i] for i in range(per_class) for label in CANONICAL_CLASSES]


def sample_row(record, number):
    row = asdict(record)
    return {"number": number, **{key: row[key] for key in (
        "image_id", "relative_path", "original_label", "source_split", "width", "height")}}


def predict(args):
    if args.per_class < 1 or args.size < 1 or args.size % 32:
        raise ValueError("Use a positive per-class count and a positive size divisible by 32")
    os.environ["YOLO_CONFIG_DIR"] = str(ROOT / "ml/artifacts/ultra_config")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch

    with ImageStore(args.input) as store:
        records = store.manifest("school_oral")
        selected = sample_school(records, args.per_class, args.seed)
    sample = [sample_row(record, i) for i, record in enumerate(selected, 1)]
    metadata = {"input_sha256": sha256(args.input), "checkpoint_sha256": sha256(CHECKPOINT),
                "source_images": len(records), "source_counts": dict(Counter(r.original_label for r in records)),
                "source_splits": dict(Counter(r.source_split or "unspecified" for r in records)),
                "seed": args.seed, "per_class": args.per_class, "size": args.size, "device": args.device,
                "score_floor": 0.001, "classes": list(NAMES), "torch_version": torch.__version__,
                "toothvlm_source": "A1C1NY/dinoV3_ToothVLM@619d30ba09bc6e3dfbf215c0e9ec2f515d62e02b",
                "dinov3_source": "facebookresearch/dinov3@6876159a11b4df116f30f667f8c9888617df0751"}
    sample_path, meta_path, results = (args.output / name for name in ("sample.json", "meta.json", "predictions.jsonl"))
    if args.resume:
        if read_json(sample_path) != sample or read_json(meta_path) != metadata or not results.exists():
            raise ValueError("Resume requires the identical sample and run metadata")
        prior = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()]
        if [r["image_id"] for r in prior] != [r["image_id"] for r in sample[:len(prior)]]:
            raise ValueError("Existing predictions are not a prefix of the sample")
    else:
        if args.output.exists() and any(args.output.iterdir()):
            raise ValueError("Output must be new or empty, or use --resume")
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(sample_path, sample)
        write_json(meta_path, metadata)
        results.touch(exist_ok=False)
        prior = []
    if len(prior) == len(sample):
        print(f"Already complete: {len(sample)} images", flush=True)
        return
    predictor = toothvlm_predictor(args.size, args.device)
    cuda = args.device != "cpu"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    with ImageStore(args.input) as store, results.open("a", encoding="utf-8") as out:
        for index, row in enumerate(sample[len(prior):], len(prior) + 1):
            with store.image(row["relative_path"]) as image:
                if cuda:
                    torch.cuda.synchronize()
                start = time.perf_counter()
                predictions = predictor(image)
                if cuda:
                    torch.cuda.synchronize()
                seconds = time.perf_counter() - start
            out.write(json.dumps({"image_id": row["image_id"], "predictions": predictions,
                                  "seconds": seconds}, allow_nan=False) + "\n")
            out.flush()
            if index % 10 == 0 or index == len(sample):
                print(f"ToothVLM {index}/{len(sample)}", flush=True)
    if cuda:
        print(f"Peak allocated GPU memory {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB", flush=True)


def load_results(output):
    sample = read_json(output / "sample.json")
    rows = [json.loads(line) for line in (output / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    if [r["image_id"] for r in rows] != [r["image_id"] for r in sample]:
        raise ValueError("Predictions do not match the complete sample")
    return sample, {r["image_id"]: r for r in rows}


def summarize(sample, results, threshold):
    groups = {}
    for label in CANONICAL_CLASSES:
        selected = [r for r in sample if r["original_label"] == label]
        counts, image_counts = Counter(), Counter()
        any_boxes = 0
        for row in selected:
            preds = [p for p in results[row["image_id"]]["predictions"] if p["score"] >= threshold]
            counts.update(p["canonical_class"] for p in preds)
            image_counts.update({p["canonical_class"] for p in preds})
            any_boxes += bool(preds)
        groups[label] = {"images": len(selected), "images_with_any_box": any_boxes,
                         "boxes_by_class": dict(counts), "images_by_predicted_class": dict(image_counts)}
    return groups


def review_card(image, row, predictions, threshold):
    canvas = Image.new("RGB", (400, 330), "#20252b")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 5), f"#{row['number']:03d} | {row['original_label']}", font=font(17), fill="white")
    with ImageOps.contain(image, (388, 248), Image.Resampling.LANCZOS) as fitted:
        left, top = (400 - fitted.width) // 2, 31 + (248 - fitted.height) // 2
        canvas.paste(fitted, (left, top))
        sx, sy = fitted.width / image.width, fitted.height / image.height
    preds = sorted((p for p in predictions if p["score"] >= threshold), key=lambda p: p["score"], reverse=True)
    for p in reversed(preds[:8]):
        x1, y1, x2, y2 = p["box"]
        box = (left + x1 * sx, top + y1 * sy, left + x2 * sx, top + y2 * sy)
        color = COLORS[p["canonical_class"]]
        draw.rectangle(box, outline=color, width=3)
        tag = f"{SHORT[p['canonical_class']]} {p['score']:.2f}"
        tx, ty = max(0, min(box[0], 340)), max(31, box[1] - 16)
        draw.rectangle((tx, ty, tx + 59, ty + 16), fill="#15191e")
        draw.text((tx + 2, ty), tag, font=font(12), fill=color)
    detail = f"{len(preds)} boxes" + (" (top 8 shown)" if len(preds) > 8 else "")
    for i, line in enumerate(textwrap.wrap(detail, width=45)[:2]):
        draw.text((8, 287 + i * 17), line, font=font(14), fill="#d6e1ec")
    return canvas


def review(args):
    if not 0.001 <= args.threshold <= 1:
        raise ValueError("Threshold must be between 0.001 and 1")
    sample, results = load_results(args.output)
    if sha256(args.input) != read_json(args.output / "meta.json")["input_sha256"]:
        raise ValueError("Input ZIP differs from the prediction run")
    folder = args.output / f"review_t{args.threshold:g}"
    if folder.exists():
        raise ValueError(f"Review folder already exists: {folder}")
    folder.mkdir(parents=True)
    write_json(folder / "summary.json", {"threshold": args.threshold, "images": len(sample),
                                        "by_source_label": summarize(sample, results, args.threshold),
                                        "note": "Image labels are not box ground truth. Counts are not accuracy."})

    def selected_preds(row):
        return [p for p in results[row["image_id"]]["predictions"] if p["score"] >= args.threshold]

    supported = set(NAMES)
    sets = [("Stratified sample", sample[i:i + 12]) for i in range(0, len(sample), 12)]
    cases = [
        ("No boxes on supported source label", [r for r in sample if r["original_label"] in supported
                                                and not selected_preds(r)]),
        ("Predictions on normal or hypodontia labels", [r for r in sample if r["original_label"] in
                                                         {"normal", "hypodontia"} and selected_preds(r)]),
        ("Other predicted classes", [r for r in sample if r["original_label"] in supported and any(
            p["canonical_class"] != r["original_label"] for p in selected_preds(r))]),
    ]
    rng = random.Random(42)
    for title, pool in cases:
        rng.shuffle(pool)
        if pool:
            sets.append((title, pool[:12]))
    links = []
    with ImageStore(args.input) as store:
        for index, (title, rows) in enumerate(sets, 1):
            cards = []
            for row in rows:
                with store.image(row["relative_path"]) as image:
                    cards.append(review_card(image, row, results[row["image_id"]]["predictions"], args.threshold))
            filename = f"sheet_{index:02d}.png"
            with contact(cards, 4) as sheet:
                sheet.save(folder / filename)
            links.append(f'<h2>{index:02d} {title}</h2><a href="{filename}"><img src="{filename}" alt="{title}"></a>')
    (folder / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>ToothVLM school pilot</title>'
        '<style>body{font:16px system-ui;background:#171c22;color:#eee;margin:2rem}img{width:100%;max-width:1600px}'
        '</style><h1>ToothVLM school pilot</h1><p>Red caries, yellow calculus, cyan mouth ulcer, '
        'purple tooth discoloration. Source labels are image-level only.</p>' + "".join(links), encoding="utf-8")
    print(f"Review saved to {folder}", flush=True)


def screen(args):
    sample, results = load_results(args.output)
    if sha256(args.input) != read_json(args.output / "meta.json")["input_sha256"]:
        raise ValueError("Input ZIP differs from the prediction run")
    path = args.output / "quality_screen.json"
    if path.exists():
        raise ValueError(f"Output already exists: {path}")
    with ImageStore(args.input) as store:
        records = {r.image_id: r for r in store.manifest("school_oral")}
        neighbours = screen_duplicates([records[r["image_id"]] for r in sample], store, dhash_threshold=6)
    numbers = {r["image_id"]: r["number"] for r in sample}
    for pair in neighbours:
        pair["number"] = numbers[pair["image_id"]]
        pair["matched_number"] = numbers[pair["matched_image_id"]]
    write_json(path, {"scope": "Sample only", "dhash_threshold": 6, "candidate_pairs": neighbours,
                      "threshold_summaries": {str(t): summarize(sample, results, t)
                                              for t in (0.1, 0.25, 0.4, 0.6, 0.8)},
                      "note": "Near matches need visual confirmation. Folder labels are not box truth."})
    print(f"Sample quality screen saved to {path}", flush=True)


def focus(args):
    if not 0.001 <= args.threshold <= 1:
        raise ValueError("Threshold must be between 0.001 and 1")
    sample, results = load_results(args.output)
    if sha256(args.input) != read_json(args.output / "meta.json")["input_sha256"]:
        raise ValueError("Input ZIP differs from the prediction run")
    by_number = {r["number"]: r for r in sample}
    if len(set(args.numbers)) != len(args.numbers) or not set(args.numbers) <= set(by_number):
        raise ValueError("Numbers must be unique sample numbers")
    folder = args.output / f"focus_t{args.threshold:g}"
    if folder.exists():
        raise ValueError(f"Focus folder already exists: {folder}")
    folder.mkdir(parents=True)
    with ImageStore(args.input) as store:
        for start in range(0, len(args.numbers), 6):
            numbers = args.numbers[start:start + 6]
            with Image.new("RGB", (1600, 330 * ((len(numbers) + 1) // 2)), "#101419") as sheet:
                for index, number in enumerate(numbers):
                    row = by_number[number]
                    with store.image(row["relative_path"]) as image:
                        for side, predictions in enumerate(([], results[row["image_id"]]["predictions"])):
                            with review_card(image, row, predictions, args.threshold) as tile:
                                if side == 0:
                                    draw = ImageDraw.Draw(tile)
                                    draw.rectangle((0, 285, 399, 329), fill="#20252b")
                                    draw.text((8, 287), "Source image", font=font(14), fill="#d6e1ec")
                                sheet.paste(tile, ((index % 2 * 2 + side) * 400, (index // 2) * 330))
                sheet.save(folder / f"focus_{start // 6 + 1:02d}.png")
    print(f"Focused comparisons saved to {folder}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("predict")
    run.add_argument("--per-class", type=int, default=20)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--size", type=int, default=1024)
    run.add_argument("--device", default="0")
    run.add_argument("--resume", action="store_true")
    view = commands.add_parser("review")
    view.add_argument("--threshold", type=float, default=0.4)
    quality = commands.add_parser("screen")
    detail = commands.add_parser("focus")
    detail.add_argument("--threshold", type=float, default=0.4)
    detail.add_argument("--numbers", type=int, nargs="+", required=True)
    for command in (run, view, quality, detail):
        command.add_argument("--input", type=Path, default=DEFAULT_INPUT)
        command.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        {"predict": predict, "review": review, "screen": screen, "focus": focus}[args.command](args)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
