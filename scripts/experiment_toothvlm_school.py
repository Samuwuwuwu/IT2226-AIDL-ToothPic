"""Compare ToothVLM resolution and overlapping crops on the fixed school pilot."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import median

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

from aidl_ml.annotation.spatial import region_halves, source_box, suppress
from aidl_ml.datasets.manifest import ImageStore
from create_visual_audit import font
from run_dental_teachers_hibogi import NAMES, sha256, toothvlm_predictor
from run_toothvlm_school_pilot import (
    CHECKPOINT,
    DEFAULT_INPUT,
    DEFAULT_OUTPUT,
    review_card,
)

VARIANTS = {"full1280": (1280, False), "halves1024": (1024, True)}
FLOOR = 0.1


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def postprocess(predictions):
    eligible = [p for p in predictions if p["score"] >= FLOOR]
    classes = sorted({p["canonical_class"] for p in eligible})
    kept = [p for name in classes for p in suppress(
        (p for p in eligible if p["canonical_class"] == name), threshold=0.5)]
    return sorted(kept, key=lambda p: p["score"], reverse=True)


def predict_variant(predictor, image, halves):
    if not halves:
        return postprocess(predictor(image))
    predictions = []
    for bounds in region_halves((0, 0, image.width, image.height)):
        with image.crop(bounds) as crop:
            for p in predictor(crop):
                if p["score"] >= FLOOR and (box := source_box(p["box"], bounds)) is not None:
                    predictions.append({**p, "box": box})
    return postprocess(predictions)


def run(args):
    os.environ["YOLO_CONFIG_DIR"] = str(ROOT / "ml/artifacts/ultra_config")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch

    sample = read_json(args.pilot / "sample.json")
    original = read_json(args.pilot / "meta.json")
    if sha256(args.input) != original["input_sha256"] or sha256(CHECKPOINT) != original["checkpoint_sha256"]:
        raise ValueError("Input or checkpoint differs from the pilot")
    size, halves = VARIANTS[args.variant]
    output = args.pilot / "variants_v1" / args.variant
    meta = {"variant": args.variant, "size": size, "halves": halves, "device": args.device,
            "input_sha256": original["input_sha256"], "checkpoint_sha256": original["checkpoint_sha256"],
            "sample_sha256": sha256(args.pilot / "sample.json"), "pilot_metadata": original,
            "torch_version": torch.__version__, "score_floor": FLOOR, "classwise_nms_iou": 0.5}
    results, metadata = output / "predictions.jsonl", output / "meta.json"
    if args.resume:
        if read_json(metadata) != meta:
            raise ValueError("Resume metadata differs")
        prior = read_rows(results)
        if [r["image_id"] for r in prior] != [r["image_id"] for r in sample[:len(prior)]]:
            raise ValueError("Existing predictions are not a sample prefix")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Output must be empty or use --resume")
        output.mkdir(parents=True, exist_ok=True)
        write_json(metadata, meta)
        results.touch(exist_ok=False)
        prior = []
    if len(prior) == len(sample):
        return
    predictor = toothvlm_predictor(size, args.device)
    cuda = args.device != "cpu"
    with ImageStore(args.input) as store, results.open("a", encoding="utf-8") as out:
        for index, row in enumerate(sample[len(prior):], len(prior) + 1):
            with store.image(row["relative_path"]) as image:
                if cuda:
                    torch.cuda.synchronize()
                start = time.perf_counter()
                predictions = predict_variant(predictor, image, halves)
                if cuda:
                    torch.cuda.synchronize()
                seconds = time.perf_counter() - start
            out.write(json.dumps({"image_id": row["image_id"], "predictions": predictions,
                                  "seconds": seconds}, allow_nan=False) + "\n")
            out.flush()
            if index % 10 == 0 or index == len(sample):
                print(f"{args.variant} {index}/{len(sample)}", flush=True)


def load_comparison(pilot):
    sample = read_json(pilot / "sample.json")
    original = read_json(pilot / "meta.json")
    if original["size"] != 1024:
        raise ValueError("The baseline must use size 1024")
    ids = [r["image_id"] for r in sample]
    paths = {"full1024": pilot, **{v: pilot / "variants_v1" / v for v in VARIANTS}}
    runs = {}
    for name, path in paths.items():
        if name != "full1024":
            meta = read_json(path / "meta.json")
            if (meta["pilot_metadata"] != original or meta["sample_sha256"] != sha256(pilot / "sample.json")
                    or meta["variant"] != name):
                raise ValueError(f"Variant metadata differs from the pilot: {name}")
        rows = read_rows(path / "predictions.jsonl")
        if [r["image_id"] for r in rows] != ids:
            raise ValueError(f"Incomplete or mismatched run: {name}")
        runs[name] = {r["image_id"]: {**r, "predictions": postprocess(r["predictions"])} for r in rows}
    return sample, runs


def group_summary(sample, run, threshold):
    groups = {}
    for label in sorted({r["original_label"] for r in sample}):
        rows = [r for r in sample if r["original_label"] == label]
        counts, any_count, matching, boxes = Counter(), 0, 0, 0
        for row in rows:
            preds = [p for p in run[row["image_id"]]["predictions"] if p["score"] >= threshold]
            names = {p["canonical_class"] for p in preds}
            counts.update(names)
            any_count += bool(names)
            matching += label in names
            boxes += len(preds)
        groups[label] = {"images": len(rows), "any": any_count, "same_label": matching,
                         "boxes": boxes, "images_by_predicted_class": dict(counts)}
    return groups


def same_label_ids(sample, run, threshold):
    return {r["number"] for r in sample if any(
        p["canonical_class"] == r["original_label"] and p["score"] >= threshold
        for p in run[r["image_id"]]["predictions"])}


def report(args):
    sample, runs = load_comparison(args.pilot)
    output = args.pilot / "variants_v1"
    path = output / "comparison.json"
    if path.exists():
        raise ValueError("Comparison already exists")
    baseline = same_label_ids(sample, runs["full1024"], 0.4)
    summary = {"note": "Folder-label agreement is not localization accuracy. All runs use classwise NMS at IoU 0.5.",
               "runs": {}}
    for name, run_rows in runs.items():
        matches = same_label_ids(sample, run_rows, 0.4)
        summary["runs"][name] = {
            "median_seconds": median(r["seconds"] for r in run_rows.values()),
            "thresholds": {str(t): group_summary(sample, run_rows, t) for t in (0.25, 0.4, 0.6)},
            "same_label_gained_vs_full1024_at_0.4": sorted(matches - baseline),
            "same_label_lost_vs_full1024_at_0.4": sorted(baseline - matches)}
    write_json(path, summary)
    print(json.dumps(summary, indent=2), flush=True)


def review(args):
    sample, runs = load_comparison(args.pilot)
    if sha256(args.input) != read_json(args.pilot / "meta.json")["input_sha256"]:
        raise ValueError("Input differs from the pilot")
    folder = args.pilot / "variants_v1" / (f"review_{args.focus}" if args.focus else "review")
    if folder.exists():
        raise ValueError("Review folder already exists")
    folder.mkdir(parents=True)
    base = same_label_ids(sample, runs["full1024"], 0.4)
    changed = set().union(*(same_label_ids(sample, r, 0.4) ^ base for r in runs.values()))
    discoloration = [r for r in sample if r["original_label"] == "tooth_discoloration"]
    selections = [
        ("Changed same-label proposals", [r for r in sample if r["number"] in changed]),
        ("Discoloration sample", discoloration),
    ]
    if args.focus:
        selections = [(f"Source folder {args.focus}", [r for r in sample if r["original_label"] == args.focus])]
    links = []
    with ImageStore(args.input) as store:
        for group, rows in selections:
            for start in range(0, len(rows), 3):
                batch = rows[start:start + 3]
                with Image.new("RGB", (1600, len(batch) * 330), "#101419") as sheet:
                    for i, row in enumerate(batch):
                        with store.image(row["relative_path"]) as image:
                            for j, name in enumerate(("source", *runs)):
                                preds = [] if name == "source" else runs[name][row["image_id"]]["predictions"]
                                if args.focus:
                                    preds = [p for p in preds if p["canonical_class"] == args.focus]
                                with review_card(image, row, preds, 0.4) as card:
                                    draw = ImageDraw.Draw(card)
                                    draw.text((8, 309), name, font=font(14), fill="#8ed6ff")
                                    sheet.paste(card, (j * 400, i * 330))
                    filename = f"sheet_{len(links) + 1:02d}.png"
                    sheet.save(folder / filename)
                links.append(f'<h2>{group}</h2><a href="{filename}"><img src="{filename}" alt="{group}"></a>')
    focus_note = f" Showing {args.focus} proposals only." if args.focus else ""
    (folder / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>ToothVLM variants</title>'
        '<style>body{background:#171c22;color:#eee;font:16px system-ui;margin:2rem}img{width:100%;max-width:1600px}</style>'
        '<h1>ToothVLM variant review</h1><p>Source, full1024, full1280, halves1024. '
        f'Red caries, yellow calculus, cyan ulcer, purple discoloration. Threshold 0.4.{focus_note}</p>'
        + "".join(links), encoding="utf-8")
    print(f"Review saved to {folder}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    execute = commands.add_parser("run")
    execute.add_argument("--variant", choices=VARIANTS, required=True)
    execute.add_argument("--device", default="0")
    execute.add_argument("--resume", action="store_true")
    commands.add_parser("report")
    view = commands.add_parser("review")
    view.add_argument("--focus", choices=NAMES, help="Show only this class on images from its source folder")
    for command in commands.choices.values():
        command.add_argument("--pilot", type=Path, default=DEFAULT_OUTPUT)
        command.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    args = parser.parse_args()
    try:
        {"run": run, "report": report, "review": review}[args.command](args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
