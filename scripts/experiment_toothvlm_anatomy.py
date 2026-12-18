"""Compare full-image ToothVLM with DINO mouth and tooth crops on the school pilot."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from statistics import median

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

from aidl_ml.annotation.spatial import anatomy_regions, source_box
from aidl_ml.datasets.manifest import ImageStore
from create_visual_audit import font
from experiment_toothvlm_school import (
    FLOOR,
    postprocess,
    read_json,
    read_rows,
    write_json,
)
from experiment_toothvlm_targeted import compare_boxes
from hibogi_spatial_models import load_teacher, predict_batch
from run_dental_teachers_hibogi import sha256, toothvlm_predictor
from run_toothvlm_school_pilot import (
    CHECKPOINT,
    DEFAULT_INPUT,
    DEFAULT_OUTPUT,
    review_card,
)

LABELS = ("caries", "tooth_discoloration")
QUERIES = {"mouth": "open mouth .", "teeth": "tooth ."}
LIMITS = {"mouth": 1, "teeth": 8}
THRESHOLD = 0.25
PADDING = 0.2
OUTPUT = "anatomy_guided_v1"
TIGHT_OUTPUT = "anatomy_tight_v1"
REFINE = "toothvlm_refinement.jsonl"
TOOTH_CLASSES = {"caries", "calculus", "tooth_discoloration"}


def crop_predictions(predictor, image, regions):
    predictions = []
    for region in regions:
        bounds = tuple(region["bounds"])
        with image.crop(bounds) as crop:
            for p in predictor(crop):
                if p["score"] >= FLOOR and (box := source_box(p["box"], bounds)) is not None:
                    predictions.append({**p, "box": box})
    return postprocess(predictions)


def pilot_data(pilot):
    sample = [r for r in read_json(pilot / "sample.json") if r["original_label"] in LABELS]
    original = read_json(pilot / "meta.json")
    baseline = {r["image_id"]: postprocess(r["predictions"]) for r in read_rows(pilot / "predictions.jsonl")}
    if not sample or any(r["image_id"] not in baseline for r in sample):
        raise ValueError("Incomplete pilot baseline")
    return sample, original, baseline


def run(args):
    os.environ["YOLO_CONFIG_DIR"] = str(ROOT / "ml/artifacts/ultra_config")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch

    sample, original, _ = pilot_data(args.pilot)
    if (sha256(args.input) != original["input_sha256"] or sha256(CHECKPOINT) != original["checkpoint_sha256"]
            or original["size"] != 1024):
        raise ValueError("Input, checkpoint or baseline size differs from the pilot")
    output = args.pilot / (TIGHT_OUTPUT if args.tight else OUTPUT)
    padding = 0.0 if args.tight else PADDING
    dino, config = load_teacher("dino", box_threshold=THRESHOLD)
    meta = {"input_sha256": original["input_sha256"], "checkpoint_sha256": original["checkpoint_sha256"],
            "sample_sha256": sha256(args.pilot / "sample.json"),
            "baseline_sha256": sha256(args.pilot / "predictions.jsonl"), "labels": list(LABELS),
            "dino": config, "queries": QUERIES, "limits": LIMITS, "padding": padding,
            "anatomy_nms_iou": 0.5, "toothvlm_nms_iou": 0.5, "score_floor": FLOOR,
            "size": 1024, "device": args.device, "torch_version": torch.__version__}
    results = output / "predictions.jsonl"
    if args.resume:
        if read_json(output / "meta.json") != meta:
            raise ValueError("Resume metadata differs")
        prior = read_rows(results)
        if [r["image_id"] for r in prior] != [r["image_id"] for r in sample[:len(prior)]]:
            raise ValueError("Existing predictions are not a sample prefix")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Output must be empty or use --resume")
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "meta.json", meta)
        results.touch(exist_ok=False)
        prior = []
    if len(prior) == len(sample):
        return
    predictor = toothvlm_predictor(1024, args.device)
    with ImageStore(args.input) as store, results.open("a", encoding="utf-8") as out:
        for row in sample[len(prior):]:
            with store.image(row["relative_path"]) as image:
                start = time.perf_counter()
                regions = {}
                for part, query in QUERIES.items():
                    proposals = predict_batch(dino, "dino", [image], query)[0]
                    regions[part] = anatomy_regions(proposals, image.size, THRESHOLD, LIMITS[part], padding)
                predictions = {part: crop_predictions(predictor, image, bounds) for part, bounds in regions.items()}
                seconds = time.perf_counter() - start
            out.write(json.dumps({"image_id": row["image_id"], "regions": regions, "predictions": predictions,
                                  "seconds": seconds}, allow_nan=False) + "\n")
            out.flush()
            print(f"Anatomy image {row['number']}", flush=True)


def load(args):
    sample, original, baseline = pilot_data(args.pilot)
    folder = args.pilot / (TIGHT_OUTPUT if args.tight else OUTPUT)
    meta = read_json(folder / "meta.json")
    if (sha256(args.input) != original["input_sha256"] or meta["input_sha256"] != original["input_sha256"]
            or meta["sample_sha256"] != sha256(args.pilot / "sample.json")
            or meta["baseline_sha256"] != sha256(args.pilot / "predictions.jsonl")):
        raise ValueError("Input, sample or baseline differs")
    rows = read_rows(folder / "predictions.jsonl")
    if [r["image_id"] for r in rows] != [r["image_id"] for r in sample]:
        raise ValueError("Anatomy results are incomplete")
    if args.with_toothvlm:
        if args.tight:
            raise ValueError("ToothVLM refinement is available with the standard crop run only")
        refine_meta = read_json(folder / "toothvlm_refinement.meta.json")
        if (refine_meta["baseline_sha256"] != sha256(args.pilot / "predictions.jsonl") or
                refine_meta["sample_sha256"] != sha256(args.pilot / "sample.json")):
            raise ValueError("ToothVLM refinement differs from the pilot")
        refined = read_rows(folder / REFINE)
        if [r["image_id"] for r in refined] != [r["image_id"] for r in sample]:
            raise ValueError("ToothVLM refinement is incomplete")
        for row, other in zip(rows, refined, strict=True):
            row["regions"]["toothvlm"] = other["regions"]
            row["predictions"]["toothvlm"] = other["predictions"]
    return folder, sample, baseline, rows


def refine(args):
    os.environ["YOLO_CONFIG_DIR"] = str(ROOT / "ml/artifacts/ultra_config")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    sample, original, baseline = pilot_data(args.pilot)
    if (sha256(args.input) != original["input_sha256"] or sha256(CHECKPOINT) != original["checkpoint_sha256"]
            or original["size"] != 1024):
        raise ValueError("Input, checkpoint or baseline size differs from the pilot")
    folder = args.pilot / OUTPUT
    if not folder.is_dir():
        raise ValueError("Run the DINO anatomy experiment first")
    meta = {"input_sha256": original["input_sha256"], "checkpoint_sha256": original["checkpoint_sha256"],
            "sample_sha256": sha256(args.pilot / "sample.json"),
            "baseline_sha256": sha256(args.pilot / "predictions.jsonl"), "device": args.device,
            "source_classes": sorted(TOOTH_CLASSES), "region_threshold": 0.4, "limit": 8,
            "padding": PADDING, "nms_iou": 0.5, "score_floor": FLOOR, "size": 1024}
    path, meta_path = folder / REFINE, folder / "toothvlm_refinement.meta.json"
    if args.resume:
        if read_json(meta_path) != meta:
            raise ValueError("Refinement resume metadata differs")
        prior = read_rows(path)
        if [r["image_id"] for r in prior] != [r["image_id"] for r in sample[:len(prior)]]:
            raise ValueError("Existing refinement is not a sample prefix")
    else:
        if path.exists() or meta_path.exists():
            raise ValueError("Refinement already exists or use --resume")
        write_json(meta_path, meta)
        path.touch(exist_ok=False)
        prior = []
    if len(prior) == len(sample):
        return
    predictor = toothvlm_predictor(1024, args.device)
    with ImageStore(args.input) as store, path.open("a", encoding="utf-8") as out:
        for row in sample[len(prior):]:
            start = time.perf_counter()
            proposals = [p for p in baseline[row["image_id"]] if p["canonical_class"] in TOOTH_CLASSES]
            regions = anatomy_regions(proposals, (row["width"], row["height"]), 0.4, 8, PADDING)
            with store.image(row["relative_path"]) as image:
                predictions = crop_predictions(predictor, image, regions)
            out.write(json.dumps({"image_id": row["image_id"], "regions": regions, "predictions": predictions,
                                  "seconds": time.perf_counter() - start}, allow_nan=False) + "\n")
            out.flush()
            print(f"Refinement image {row['number']}", flush=True)


def covered_fraction(box, bounds):
    x1, y1, x2, y2 = box
    a, b, c, d = bounds
    area = (x2 - x1) * (y2 - y1)
    return max(0, min(x2, c) - max(x1, a)) * max(0, min(y2, d) - max(y1, b)) / area if area > 0 else 0


def report(args):
    folder, sample, baseline, rows = load(args)
    path = folder / ("comparison_refined.json" if args.with_toothvlm else "comparison.json")
    if path.exists():
        raise ValueError("Comparison already exists")
    summary = {"note": "Folder agreement and baseline overlap are proxies, not accuracy. No reference boxes.",
               "thresholds": {}, "per_image_at_0.4": []}
    variants = ("full", "mouth", "teeth", "toothvlm") if args.with_toothvlm else ("full", "mouth", "teeth")
    for threshold in (0.1, 0.25, 0.4, 0.6, 0.8):
        groups = {label: {variant: {"images": 0, "boxes": 0, "gained": [], "lost": [],
                                   "matched_baseline_boxes": 0, "baseline_boxes": 0,
                                   "baseline_boxes_covered_by_crop": 0, "images_without_crop": 0}
                          for variant in variants} for label in LABELS}
        for item, row in zip(sample, rows, strict=True):
            label = item["original_label"]
            original = [p for p in baseline[item["image_id"]] if p["canonical_class"] == label and p["score"] >= threshold]
            for variant in variants:
                regions = row["regions"].get(variant, [])
                preds = original if variant == "full" else [p for p in row["predictions"][variant]
                    if p["canonical_class"] == label and p["score"] >= threshold]
                matched, _, _ = compare_boxes(original, preds)
                stat = groups[label][variant]
                stat["images"] += bool(preds)
                stat["boxes"] += len(preds)
                stat["baseline_boxes"] += len(original)
                stat["matched_baseline_boxes"] += matched
                if variant != "full":
                    stat["images_without_crop"] += not regions
                    stat["baseline_boxes_covered_by_crop"] += sum(any(covered_fraction(p["box"], r["bounds"]) >= 0.8
                                                                      for r in regions) for p in original)
                    if preds and not original:
                        stat["gained"].append(item["number"])
                    if original and not preds:
                        stat["lost"].append(item["number"])
                else:
                    stat["baseline_boxes_covered_by_crop"] = None
                if threshold == 0.4:
                    summary["per_image_at_0.4"].append({"number": item["number"], "label": label,
                        "variant": variant, "boxes": len(preds), "crop_count": len(regions),
                        "matched_baseline": matched})
        summary["thresholds"][str(threshold)] = groups
    summary["median_seconds_per_image"] = median(r["seconds"] for r in rows)
    write_json(path, summary)
    print(json.dumps(summary["thresholds"]["0.4"], indent=2), flush=True)


def anatomy_card(image, row, regions):
    card = review_card(image, row, [], 0.4)
    draw = ImageDraw.Draw(card)
    with ImageOps.contain(image, (388, 248), Image.Resampling.LANCZOS) as fitted:
        left, top = (400 - fitted.width) // 2, 31 + (248 - fitted.height) // 2
        sx, sy = fitted.width / image.width, fitted.height / image.height
    for part, color in (("mouth", "#36dcff"), ("teeth", "#73ff7b"), ("toothvlm", "#ffe04c")):
        for r in regions.get(part, []):
            x1, y1, x2, y2 = r["bounds"]
            draw.rectangle((left + x1 * sx, top + y1 * sy, left + x2 * sx, top + y2 * sy),
                           outline=color, width=2)
    draw.rectangle((0, 283, 399, 329), fill="#20252b")
    draw.text((8, 288), f"Mouth {len(regions['mouth'])} | teeth {len(regions['teeth'])}"
              + (f" | ToothVLM {len(regions['toothvlm'])}" if "toothvlm" in regions else ""), font=font(14), fill="white")
    return card


def review(args):
    folder, sample, baseline, rows = load(args)
    dest = folder / ("review_refined" if args.with_toothvlm else "review")
    if dest.exists():
        raise ValueError("Review already exists")
    dest.mkdir()
    links = []
    with ImageStore(args.input) as store:
        for start in range(0, len(sample), 3):
            batch = list(zip(sample[start:start + 3], rows[start:start + 3], strict=True))
            names = ("source", "crop regions", "full", "mouth crop", "tooth crops")
            if args.with_toothvlm:
                names += ("ToothVLM crops",)
            with Image.new("RGB", (len(names) * 400, len(batch) * 330), "#101419") as sheet:
                for i, (item, row) in enumerate(batch):
                    label = item["original_label"]
                    panels = ([], None, baseline[item["image_id"]], row["predictions"]["mouth"],
                              row["predictions"]["teeth"])
                    if args.with_toothvlm:
                        panels += (row["predictions"]["toothvlm"],)
                    with store.image(item["relative_path"]) as image:
                        for j, (name, preds) in enumerate(zip(names, panels, strict=True)):
                            with (anatomy_card(image, item, row["regions"]) if preds is None else
                                  review_card(image, item, [p for p in preds if p["canonical_class"] == label], 0.4)) as card:
                                ImageDraw.Draw(card).text((8, 309), name, font=font(14), fill="#8ed6ff")
                                sheet.paste(card, (j * 400, i * 330))
                filename = f"sheet_{start // 3 + 1:02d}.png"
                sheet.save(dest / filename)
            links.append(f'<p><a href="{filename}"><img src="{filename}" alt="Anatomy comparison"></a></p>')
    (dest / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>Anatomy crops</title>'
        '<style>body{background:#171c22;color:#eee;font:16px system-ui;margin:2rem}img{width:100%;max-width:2000px}</style>'
        '<h1>Anatomy crop comparison</h1><p>Source, DINO crops, full-image target, mouth crop target, tooth crop target. '
        'Cyan is mouth, green is DINO tooth and yellow is ToothVLM candidate crop. Disease boxes use the folder '
        'class at score 0.4. Up to eight are shown.</p>'
        + "".join(links), encoding="utf-8")
    print(f"Review saved to {dest}", flush=True)


def local_predictions(predictions, bounds, label):
    """Clip source-coordinate detections to a crop for the zoom review."""
    x1, y1, x2, y2 = bounds
    result = []
    for p in predictions:
        if p["canonical_class"] != label:
            continue
        a, b, c, d = p["box"]
        a, b, c, d = max(a, x1), max(b, y1), min(c, x2), min(d, y2)
        if c > a and d > b:
            result.append({**p, "box": (a - x1, b - y1, c - x1, d - y1)})
    return result


def zoom_review(args):
    folder, sample, _, rows = load(args)
    dest = folder / ("zoom_review_refined" if args.with_toothvlm else "zoom_review")
    if dest.exists():
        raise ValueError("Zoom review already exists")
    dest.mkdir()
    parts = ["mouth", "teeth"] + (["toothvlm"] if args.with_toothvlm else [])
    links = []
    with ImageStore(args.input) as store:
        for start in range(0, len(sample), 3):
            batch = list(zip(sample[start:start + 3], rows[start:start + 3], strict=True))
            with Image.new("RGB", (400 * (1 + len(parts)), len(batch) * 330), "#101419") as sheet:
                for k, (item, row) in enumerate(batch):
                    with store.image(item["relative_path"]) as image:
                        with review_card(image, item, [], 0.4) as card:
                            sheet.paste(card, (0, k * 330))
                        for j, part in enumerate(parts, 1):
                            regions = row["regions"][part]
                            if not regions:
                                ImageDraw.Draw(sheet).text((j * 400 + 8, k * 330 + 10), "No crop", font=font(17), fill="white")
                                continue
                            bounds = tuple(regions[0]["bounds"])
                            preds = local_predictions(row["predictions"][part], bounds, item["original_label"])
                            with image.crop(bounds) as crop, review_card(crop, item, preds, 0.4) as card:
                                ImageDraw.Draw(card).text((8, 309), f"{part} | top crop", font=font(14), fill="#8ed6ff")
                                sheet.paste(card, (j * 400, k * 330))
                name = f"sheet_{start // 3 + 1:02d}.png"
                sheet.save(dest / name)
            links.append(f'<p><a href="{name}"><img src="{name}" alt="Crop detail"></a></p>')
    (dest / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>Crop detail</title>'
        '<style>body{background:#171c22;color:#eee;font:16px system-ui;margin:2rem}img{width:100%;max-width:1600px}</style>'
        '<h1>Crop detail</h1><p>Source and the highest-scoring crop for each method. '
        'Boxes are mapped from merged predictions at score 0.4.</p>' + "".join(links), encoding="utf-8")
    print(f"Zoom review saved to {dest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    execute = commands.add_parser("run")
    execute.add_argument("--device", default="0")
    execute.add_argument("--resume", action="store_true")
    execute.add_argument("--tight", action="store_true", help="Use unpadded DINO regions")
    refinement = commands.add_parser("refine")
    refinement.add_argument("--device", default="0")
    refinement.add_argument("--resume", action="store_true")
    for name in ("report", "review", "zoom-review"):
        command = commands.add_parser(name)
        command.add_argument("--with-toothvlm", action="store_true")
        command.add_argument("--tight", action="store_true", help="Read the unpadded DINO run")
    for command in commands.choices.values():
        command.add_argument("--pilot", type=Path, default=DEFAULT_OUTPUT)
        command.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    args = parser.parse_args()
    try:
        {"run": run, "refine": refine, "report": report, "review": review, "zoom-review": zoom_review}[args.command](args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
