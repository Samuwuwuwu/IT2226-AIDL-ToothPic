"""Re-evaluate saved dental detections by reference-site coverage."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from PIL import ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

from aidl_ml.annotation.coverage import coverage_metrics, prepare_coverage
from aidl_ml.annotation.evaluation import box_iou
from aidl_ml.annotation.schemas import xywh_to_xyxy
from aidl_ml.datasets.manifest import ImageStore
from create_visual_audit import card, save_sheet
from evaluate_hibogi_benchmark import select_predictions
from prepare_hibogi_benchmark import read_source

MODES = ("center", "iog25", "iog50", "iog75")
THRESHOLDS = [0.001, 0.005, 0.01, 0.02] + [i / 20 for i in range(1, 20)]
DATA = ROOT / "data"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_references(benchmark, source):
    manifest_path = benchmark / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if sha256(source) != manifest["source_sha256"]:
        raise ValueError("Source ZIP does not match the benchmark provenance")
    reference = json.loads((benchmark / "reference.coco.json").read_text(encoding="utf-8"))
    original = defaultdict(Counter)
    for a in reference["annotations"]:
        original[a["image_id"]][(a["icdas"], tuple(a["bbox"]))] += 1
    with ZipFile(source) as archive:
        source_records = read_source(archive)
    images, refs = {}, {}
    for item in manifest["images"]:
        record = source_records[Path(item["file_name"]).name]
        positives = Counter((grade, tuple(box)) for grade, box in record["boxes"] if grade != "D0")
        if positives != original[item["id"]]:
            raise ValueError(f"Reference mismatch for image {item['id']}")
        images[item["id"]] = item
        refs[item["id"]] = {"positive": [], "negative": []}
        for grade, bbox in record["boxes"]:
            key = "negative" if grade == "D0" else "positive"
            refs[item["id"]][key].append({"box": xywh_to_xyxy(bbox), "grade": grade})
    return manifest_path, images, refs, {i["id"] for i in manifest["images"] if i["pilot"]}


def load_run(path, name, manifest_path, ids):
    meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
    if meta["model"] != name or meta["manifest_sha256"] != sha256(manifest_path) or meta.get("limit") or meta.get("pilot_only"):
        raise ValueError(f"Incompatible run {name}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    predictions = {r["image_id"]: select_predictions(r["predictions"], "strict") for r in rows}
    if len(rows) != len(ids) or set(predictions) != ids:
        raise ValueError(f"Incomplete run {name}")
    return predictions


def prepare_run(predictions, images, refs, reference_images):
    prepared = {}
    for mode in MODES:
        prepared[mode] = {}
        for image_id, item in images.items():
            row = prepare_coverage(predictions[image_id], refs[image_id]["positive"], refs[image_id]["negative"], mode)
            row["size"] = (reference_images[image_id]["width"], reference_images[image_id]["height"])
            prepared[mode][image_id] = row
    return prepared


def review(output, benchmark, images, refs, prepared, thresholds, pilot):
    remainder = set(images) - pilot
    rng = random.Random(42)
    chosen = []
    for cohort in ("drive", "mild", "d0"):
        pool = sorted(i for i in remainder if images[i]["cohort"] == cohort)
        chosen.extend((i, "seeded sample") for i in rng.sample(pool, min(2, len(pool))))
    used = {i for i, _ in chosen}

    def iou_hits(image_id, predictions):
        return sum(1 << i for i, ref in enumerate(refs[image_id]["positive"])
                   if any(box_iou(p["box"], ref["box"]) >= 0.5 for p in predictions))

    for name in ("yolo", "toothvlm"):
        center = prepared[name]["center"]
        gains = {}
        for i in remainder - used:
            selected = [p for p in center[i]["predictions"] if p["score"] >= thresholds[name]]
            covered = 0
            for p in selected:
                covered |= p["positive"]
            gains[i] = (covered & ~iou_hits(i, selected)).bit_count()
        extra = sorted((i for i in gains if gains[i]), key=lambda i: (gains[i], -i), reverse=True)[:2]
        chosen.extend((i, f"{name} center hits beyond IoU50") for i in extra)
        used.update(extra)
    center = prepared["toothvlm"]["center"]
    d0_hits = {i: sum(bool(p["negative"]) for p in center[i]["predictions"]
                      if p["score"] >= thresholds["toothvlm"]) for i in remainder - used}
    extra = sorted((i for i in d0_hits if d0_hits[i]), key=lambda i: (d0_hits[i], -i), reverse=True)[:2]
    chosen.extend((i, "ToothVLM D0 coverage") for i in extra)
    used.update(extra)
    missing = sorted((i for i in remainder - used if center[i]["positive"] and not any(
        p["score"] >= thresholds["toothvlm"] and p["positive"] for p in center[i]["predictions"])),
        key=lambda i: (center[i]["positive"], -i), reverse=True)[:2]
    chosen.extend((i, "ToothVLM missed all reference centers") for i in missing)
    used.update(missing)
    alarms = sorted((i for i in remainder - used if not center[i]["positive"] and any(
        p["score"] >= thresholds["toothvlm"] for p in center[i]["predictions"])))[:2]
    chosen.extend((i, "ToothVLM prediction on D0-only image") for i in alarms)
    output.mkdir(parents=True, exist_ok=True)
    links, cards = [], []
    with ImageStore(benchmark / "images.zip") as store:
        for index, (image_id, reason) in enumerate(chosen, 1):
            with store.image(images[image_id]["file_name"]) as image:
                with image.copy() as annotated:
                    draw = ImageDraw.Draw(annotated)
                    for kind, color in (("positive", "#55ff66"), ("negative", "#36dcff")):
                        for ref in refs[image_id][kind]:
                            draw.rectangle(ref["box"], outline=color, width=4)
                    cards.append(card(annotated, f"#{image_id} reference", detail=reason))
                for name in ("yolo", "toothvlm"):
                    row = prepared[name]["center"][image_id]
                    selected = [p for p in row["predictions"] if p["score"] >= thresholds[name]]
                    pos = neg = 0
                    with image.copy() as annotated:
                        draw = ImageDraw.Draw(annotated)
                        for p in selected[:12]:
                            color = ("#ff9b35" if p["positive"] and p["negative"] else
                                     "#55ff66" if p["positive"] else "#ff4e72" if p["negative"] else "#aaaaaa")
                            draw.rectangle(p["box"], outline=color, width=4)
                        for p in selected:
                            pos |= p["positive"]
                            neg |= p["negative"]
                        cards.append(card(annotated, f"#{image_id} {name}", detail=(
                            f"{len(selected)} boxes | center {pos.bit_count()}/{row['positive']}"
                            f" | IoU50 {iou_hits(image_id, selected).bit_count()}"
                            f"{' | top 12 shown' if len(selected) > 12 else ''}"
                            f" | D0 {neg.bit_count()}/{row['negative']}")))
            if index % 2 == 0 or index == len(chosen):
                filename = f"sheet_{(index + 1) // 2:02d}.png"
                save_sheet(output / filename, cards, 3)
                links.append(f'<p>{filename}</p><img src="{filename}" alt="Coverage comparison">')
                cards = []
    (output / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>Coverage review</title>'
        '<style>body{font:16px system-ui;background:#171c22;color:#eee;margin:2rem}img{width:100%;max-width:1440px}'
        '</style><h1>Reference-center coverage</h1><p>Green covers a positive reference. Cyan marks D0 in references. '
        'Red covers D0 only, orange covers both, gray covers no annotated center. '
        'Predictions use the previous IoU-selected thresholds.</p>' + "".join(links), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DATA / "external/hibogi/benchmark_v1")
    parser.add_argument("--source-zip", type=Path, default=DATA / "external/hibogi/source_mirror.zip")
    parser.add_argument("--previous", type=Path, default=DATA / "annotations/dental_teacher_hibogi_v1/review_v2/metrics.json")
    parser.add_argument("--run", action="append", required=True, metavar="MODEL=JSONL")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory must be new or empty")
    manifest_path, images, refs, pilot = load_references(args.benchmark, args.source_zip)
    reference = json.loads((args.benchmark / "reference.coco.json").read_text(encoding="utf-8"))
    image_info = {i["id"]: i for i in reference["images"]}
    previous = json.loads(args.previous.read_text(encoding="utf-8"))["runs"]
    ids, remainder = set(images), set(images) - pilot
    prepared, thresholds, results = {}, {}, {}
    for spec in args.run:
        name, sep, filename = spec.partition("=")
        if not sep or name not in {"yolo", "toothvlm"} or name in prepared:
            parser.error("Use unique yolo=PATH and toothvlm=PATH runs")
        predictions = load_run(Path(filename), name, manifest_path, ids)
        prepared[name] = prepare_run(predictions, images, refs, image_info)
        threshold = previous[name]["threshold_selected_on_pilot"]
        thresholds[name] = threshold
        results[name] = {}
        for mode, rows in prepared[name].items():
            record = {"previous_threshold": threshold,
                      "full_at_previous": coverage_metrics(ids, rows, threshold),
                      "remainder_at_previous": coverage_metrics(remainder, rows, threshold)}
            if mode in {"center", "iog50"}:
                sweep = [{"threshold": t, **coverage_metrics(pilot, rows, t, detailed=False)} for t in THRESHOLDS]
                best = max(sweep, key=lambda r: (r["coverage_f1"], r["hit_precision"], r["threshold"]))
                record.update({"pilot_sweep": sweep, "selected_threshold": best["threshold"],
                               "remainder_at_selected": coverage_metrics(remainder, rows, best["threshold"])})
            results[name][mode] = record
    if set(prepared) != {"yolo", "toothvlm"}:
        parser.error("Both model runs are required")
    whole = {}
    for i in ids:
        w, h = image_info[i]["width"], image_info[i]["height"]
        whole[i] = prepare_coverage([{"box": (0, 0, w, h), "score": 1.0}], refs[i]["positive"],
                                    refs[i]["negative"], "center")
        whole[i]["size"] = (w, h)
    report = {"images": len(ids), "pilot": len(pilot), "remainder": len(remainder), "runs": results,
              "whole_image_baseline_remainder": coverage_metrics(remainder, whole, 0.0)}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.review:
        review(args.output / "review", args.benchmark, images, refs, prepared, thresholds, pilot)
    for name, modes in results.items():
        for mode in ("center", "iog50"):
            m = modes[mode]["remainder_at_previous"]
            print(f"{name} {mode}: hit precision {m['hit_precision']:.3f}, coverage recall {m['coverage_recall']:.3f}, "
                  f"D0 specificity {m['negative_specificity']:.3f}")


if __name__ == "__main__":
    main()
