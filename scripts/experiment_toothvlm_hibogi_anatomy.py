"""Measure ToothVLM mouth and tooth crops on the fixed HI Bogi caries pilot."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

from aidl_ml.annotation.schemas import xywh_to_xyxy
from aidl_ml.annotation.spatial import source_box, suppress
from aidl_ml.datasets.manifest import ImageStore
from create_visual_audit import font
from evaluate_hibogi_benchmark import coco_metrics, operating_metrics
from experiment_toothvlm_anatomy import covered_fraction
from experiment_toothvlm_school import read_json, read_rows, write_json
from run_dental_teachers_hibogi import sha256, toothvlm_predictor
from run_toothvlm_school_pilot import CHECKPOINT

BENCHMARK = ROOT / "data/external/hibogi/benchmark_v1"
REGIONS = ROOT / "data/annotations/hibogi_anatomy_v2/dino_regions.jsonl"
BASELINE = ROOT / "data/annotations/dental_teacher_hibogi_v1/toothvlm.jsonl"
OUTPUT = ROOT / "data/annotations/hibogi_toothvlm_anatomy_v1"
FLOOR = 0.001


def caries_boxes(predictions):
    return suppress((p for p in predictions if p["canonical_class"] == "caries" and p["score"] >= FLOOR),
                    threshold=0.5, limit=100)


def crop_caries(predictor, image, regions):
    predictions = []
    for region in regions:
        bounds = tuple(region["bounds"])
        with image.crop(bounds) as crop:
            for p in caries_boxes(predictor(crop)):
                if (box := source_box(p["box"], bounds)) is not None:
                    predictions.append({**p, "box": box})
    return caries_boxes(predictions)


def maximum_center_matches(edges):
    assigned = {}

    def augment(k, seen):
        for j in edges[k]:
            if j in seen:
                continue
            seen.add(j)
            if j not in assigned or augment(assigned[j], seen):
                assigned[j] = k
                return True
        return False

    for k in range(len(edges)):
        augment(k, set())
    return len(assigned)


def center_metrics(ids, predictions, refs, images):
    """Match reference centers to distinct predictions, ignoring excess box area."""
    hits = covered = total = count = 0
    areas = []
    for i in ids:
        centers = [((r["box"][0] + r["box"][2]) / 2, (r["box"][1] + r["box"][3]) / 2)
                   for r in refs[i]]
        boxes = [p["box"] for p in predictions[i]]
        edges = [[j for j, (x, y) in enumerate(centers) if b[0] <= x <= b[2] and b[1] <= y <= b[3]]
                 for b in boxes]
        hits += maximum_center_matches(edges)
        covered += len({j for edge in edges for j in edge})
        total += len(centers)
        count += len(boxes)
        areas.extend((b[2] - b[0]) * (b[3] - b[1]) / (images[i]["width"] * images[i]["height"]) for b in boxes)
    return {"matched": hits, "predictions": count, "references": total,
            "precision": hits / count if count else None, "recall": hits / total if total else None,
            "any_box_center_coverage": covered / total if total else None,
            "mean_prediction_area_fraction": mean(areas) if areas else None}


def inputs(args):
    manifest_path = args.benchmark / "manifest.json"
    manifest = read_json(manifest_path)["images"]
    sample = [r for r in manifest if r["pilot"]]
    region_meta = read_json(args.regions.with_suffix(".meta.json"))
    base_meta = read_json(args.baseline.with_suffix(".meta.json"))
    if (region_meta["teacher"] != "dino" or region_meta["manifest_sha256"] != sha256(manifest_path)
            or base_meta["manifest_sha256"] != sha256(manifest_path) or base_meta["size"] != 1024
            or base_meta["checkpoint_sha256"] != sha256(CHECKPOINT)):
        raise ValueError("Region or baseline metadata differs from the benchmark")
    regions = {r["image_id"]: r for r in read_rows(args.regions)}
    baseline = {r["image_id"]: caries_boxes(r["predictions"]) for r in read_rows(args.baseline)}
    if not all(r["id"] in regions and r["id"] in baseline for r in sample):
        raise ValueError("Incomplete regions or baseline")
    meta = {"manifest_sha256": sha256(manifest_path), "reference_sha256": sha256(args.benchmark / "reference.coco.json"),
            "regions_sha256": sha256(args.regions), "baseline_sha256": sha256(args.baseline),
            "checkpoint_sha256": base_meta["checkpoint_sha256"], "dino_configuration": region_meta["configuration"],
            "score_floor": FLOOR, "nms_iou": 0.5, "size": 1024, "scope": "fixed pilot"}
    return sample, regions, baseline, meta


def run(args):
    os.environ["YOLO_CONFIG_DIR"] = str(ROOT / "ml/artifacts/ultra_config")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch

    sample, regions, _, meta = inputs(args)
    meta.update(device=args.device, torch_version=torch.__version__)
    path, metadata = args.output / "predictions.jsonl", args.output / "meta.json"
    if args.resume:
        if read_json(metadata) != meta:
            raise ValueError("Resume metadata differs")
        prior = read_rows(path)
        if [r["image_id"] for r in prior] != [r["id"] for r in sample[:len(prior)]]:
            raise ValueError("Existing results are not a sample prefix")
    else:
        if args.output.exists() and any(args.output.iterdir()):
            raise ValueError("Output must be empty or use --resume")
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(metadata, meta)
        path.touch(exist_ok=False)
        prior = []
    if len(prior) == len(sample):
        return
    predictor = toothvlm_predictor(1024, args.device)
    with ImageStore(args.benchmark / "images.zip") as store, path.open("a", encoding="utf-8") as out:
        for index, item in enumerate(sample[len(prior):], len(prior) + 1):
            i = item["id"]
            start = time.perf_counter()
            with store.image(item["file_name"]) as image:
                predictions = {part: crop_caries(predictor, image, regions[i][part]) for part in ("mouth", "tooth")}
            out.write(json.dumps({"image_id": i, "predictions": predictions,
                                  "seconds": time.perf_counter() - start}, allow_nan=False) + "\n")
            out.flush()
            if index % 10 == 0 or index == len(sample):
                print(f"HI Bogi ToothVLM crops {index}/{len(sample)}", flush=True)


def results(args):
    sample, regions, baseline, meta = inputs(args)
    saved = read_json(args.output / "meta.json")
    if any(saved.get(k) != v for k, v in meta.items()):
        raise ValueError("Saved run differs from inputs")
    rows = read_rows(args.output / "predictions.jsonl")
    if [r["image_id"] for r in rows] != [r["id"] for r in sample]:
        raise ValueError("Crop predictions are incomplete")
    reference = read_json(args.benchmark / "reference.coco.json")
    images = {r["id"]: r for r in reference["images"]}
    refs = defaultdict(list)
    for a in reference["annotations"]:
        refs[a["image_id"]].append({"bbox": a["bbox"], "box": xywh_to_xyxy(a["bbox"]), "grade": a["icdas"]})
    predictions = {"full": {r["id"]: baseline[r["id"]] for r in sample}}
    for part in ("mouth", "tooth"):
        predictions[part] = {r["image_id"]: r["predictions"][part] for r in rows}
    return sample, regions, images, refs, predictions


def report(args):
    sample, regions, images, refs, predictions = results(args)
    path = args.output / "metrics.json"
    if path.exists():
        raise ValueError("Metrics already exist")
    ids = {r["id"] for r in sample}
    summary = {"protocol": "Fixed pilot, caries class only, NMS 0.5, max 100, AP down to 0.001. "
               "Center metrics use one-to-one matching at score 0.4 and ignore excess area.", "images": len(ids), "runs": {}}
    for part, preds in predictions.items():
        ranked = {i: [{**p, "rank": p["score"]} for p in boxes] for i, boxes in preds.items()}
        selected = {i: [p for p in boxes if p["score"] >= 0.4] for i, boxes in ranked.items()}
        summary["runs"][part] = {"coco": coco_metrics(ids, images, ranked, refs),
            "iou50_at_0.4": operating_metrics(ids, selected, refs, 0.5),
            "center_at_0.4": center_metrics(ids, selected, refs, images)}
        if part != "full":
            visibility = [max((covered_fraction(r["box"], b["bounds"]) for b in regions[i][part]), default=0)
                          for i in ids for r in refs[i]]
            summary["runs"][part]["reference_coverage_in_crops"] = {
                "fraction_at_least_80pct_visible": sum(v >= 0.8 for v in visibility) / len(visibility),
                "mean_visible_fraction": mean(visibility)}
    write_json(path, summary)
    print(json.dumps(summary, indent=2), flush=True)


def review(args):
    sample, _, _, refs, predictions = results(args)
    dest = args.output / "review"
    if dest.exists():
        raise ValueError("Review already exists")
    dest.mkdir()
    # Include fixed examples and cases where the crop methods change center coverage.
    def hits(i, part):
        return center_metrics([i], {i: [p for p in predictions[part][i] if p["score"] >= 0.4]}, refs,
                              {i: {"width": 640, "height": 640}})["matched"]

    chosen = [r for r in sample[:6]]
    changed = [r for r in sample[6:] if len({hits(r["id"], v) for v in predictions}) > 1]
    chosen += changed[:12]
    links = []
    with ImageStore(args.benchmark / "images.zip") as store:
        for start in range(0, len(chosen), 3):
            batch = chosen[start:start + 3]
            with Image.new("RGB", (1600, 330 * len(batch)), "#171c22") as sheet:
                for k, row in enumerate(batch):
                    i = row["id"]
                    with store.image(row["file_name"]) as image:
                        for j, part in enumerate(("reference", "full", "mouth", "tooth")):
                            with Image.new("RGB", (400, 330), "#20252b") as card:
                                draw = ImageDraw.Draw(card)
                                draw.text((8, 5), f"#{i:03d} | {part}", font=font(17), fill="white")
                                with ImageOps.contain(image, (388, 280), Image.Resampling.LANCZOS) as fitted:
                                    x, y = (400 - fitted.width) // 2, 32 + (280 - fitted.height) // 2
                                    card.paste(fitted, (x, y))
                                    sx, sy = fitted.width / image.width, fitted.height / image.height
                                boxes = [(r["box"], "#73ff7b") for r in refs[i]]
                                if part != "reference":
                                    boxes += [(p["box"], "#ff6868") for p in predictions[part][i] if p["score"] >= 0.4]
                                for (a, b, c, d), color in boxes:
                                    draw.rectangle((x + a * sx, y + b * sy, x + c * sx, y + d * sy), outline=color, width=2)
                                draw.text((8, 310), "Green reference | red prediction", font=font(13), fill="white")
                                sheet.paste(card, (j * 400, k * 330))
                name = f"sheet_{start // 3 + 1:02d}.png"
                sheet.save(dest / name)
                links.append(f'<p><a href="{name}"><img src="{name}" alt="Review"></a></p>')
    (dest / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>HI Bogi crop review</title>'
        '<style>body{background:#171c22;color:#eee;font:16px system-ui;margin:2rem}img{width:100%;max-width:1600px}</style>'
        '<h1>HI Bogi crop review</h1><p>Reference, full, mouth and tooth. Green is reference, red is prediction at 0.4. '
        'Includes fixed and change-selected examples.</p>' + "".join(links), encoding="utf-8")
    print(f"Review saved to {dest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    execute = commands.add_parser("run")
    execute.add_argument("--device", default="0")
    execute.add_argument("--resume", action="store_true")
    commands.add_parser("report")
    commands.add_parser("review")
    for command in commands.choices.values():
        command.add_argument("--benchmark", type=Path, default=BENCHMARK)
        command.add_argument("--regions", type=Path, default=REGIONS)
        command.add_argument("--baseline", type=Path, default=BASELINE)
        command.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    try:
        {"run": run, "report": report, "review": review}[args.command](args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
