"""Evaluate anatomy-first crops, tiles and prompts on the fixed HI Bogi split."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from evaluate_hibogi_benchmark import coco_metrics, operating_metrics
from run_hibogi_spatial import VARIANTS, lines, sha

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

from aidl_ml.annotation.prompts import Labels
from aidl_ml.annotation.schemas import xywh_to_xyxy
from aidl_ml.annotation.spatial import region_halves, suppress, tiles

TEACHERS = ("dino", "florence")
PARTS = ("mouth", "tooth")
QUERIES = ("visual", "caries")


def ranked(rows, ids, labels=None):
    result = {}
    for i in ids:
        candidates = rows[i]["predictions"]
        if labels is not None:
            candidates = [p for p in candidates if labels.resolve(p["phrase"]) == "caries"]
        result[i] = [{**p, "rank": p.get("score") or 0.0} for p in suppress(candidates)]
    return result


def at_threshold(predictions, threshold):
    return {i: [p for p in boxes if p["rank"] >= threshold] for i, boxes in predictions.items()}


def summarize(ids, images, refs, rows, labels):
    predictions = ranked(rows, ids)
    strict = ranked(rows, ids, labels)
    return {"coco": coco_metrics(ids, images, predictions, refs),
            "iou50": operating_metrics(ids, predictions, refs, 0.5),
            "strict": {"coco": coco_metrics(ids, images, strict, refs),
                       "iou50": operating_metrics(ids, strict, refs, 0.5)}}, predictions


def choose_threshold(ids, predictions, refs):
    options = [(t / 20, operating_metrics(ids, at_threshold(predictions, t / 20), refs, 0.5))
               for t in range(1, 21)]
    return max(options, key=lambda p: (p[1]["f1"] or 0, p[1]["precision"] or 0, p[0]))


def region_coverage(ids, images, refs, region_rows, part):
    visible, counts, areas = [], [], []
    for i in ids:
        w, h = images[i]["width"], images[i]["height"]
        if part == "tiles":
            bounds = tiles((w, h))
        elif part == "halves":
            bounds = [b for r in region_rows[i]["mouth"] for b in region_halves(tuple(r["bounds"]))]
        else:
            bounds = [r["bounds"] for r in region_rows[i][part]]
        counts.append(len(bounds))
        areas.extend((b[2] - b[0]) * (b[3] - b[1]) / (w * h) for b in bounds)
        for ref in refs[i]:
            x1, y1, x2, y2 = ref["box"]
            area = (x2 - x1) * (y2 - y1)
            visible.append(max((max(0, min(x2, b[2]) - max(x1, b[0])) *
                                max(0, min(y2, b[3]) - max(y1, b[1])) / area for b in bounds), default=0))
    return {"boxes": len(visible), "fraction_at_least_80pct_visible":
            sum(v >= 0.8 for v in visible) / len(visible) if visible else None,
            "mean_visible_fraction": statistics.mean(visible) if visible else None,
            "mean_crops_per_image": statistics.mean(counts) if counts else None,
            "images_without_crops": counts.count(0), "mean_crop_area_fraction": statistics.mean(areas) if areas else None}


def load_runs(specs, scope, ids, manifest_sha, region_hashes, parser):
    result = {}
    for spec in specs:
        name, sep, filename = spec.partition("=")
        if not sep or name not in TEACHERS or name in result:
            parser.error("Use unique dino=PATH and florence=PATH arguments")
        path = Path(filename)
        meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        if (meta["teacher"] != name or meta["scope"] != scope or meta["manifest_sha256"] != manifest_sha
                or meta["region_sha256"] != region_hashes):
            parser.error(f"{name} {scope} metadata does not match")
        rows = defaultdict(dict)
        for row in lines(path):
            variant, i = row["variant"], row["image_id"]
            if variant not in meta["variants"] or i in rows[variant]:
                parser.error(f"Unexpected or duplicate {name} row")
            rows[variant][i] = row
        if set(rows) != set(meta["variants"]) or any(set(r) != ids for r in rows.values()):
            parser.error(f"Incomplete {name} {scope} run")
        result[name] = rows
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--dino-regions", type=Path, required=True)
    parser.add_argument("--florence-regions", type=Path, required=True)
    parser.add_argument("--pilot", action="append", required=True, metavar="TEACHER=PATH")
    parser.add_argument("--remainder", action="append", default=[], metavar="TEACHER=PATH")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    manifest_path = args.benchmark / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))["images"]
    pilot = {r["id"] for r in manifest if r["pilot"]}
    remainder = {r["id"] for r in manifest} - pilot
    region_paths = {"dino": args.dino_regions, "florence": args.florence_regions}
    region_hashes = {name: sha(path) for name, path in region_paths.items()}
    region_rows = {name: {r["image_id"]: r for r in lines(path)} for name, path in region_paths.items()}
    reference = json.loads((args.benchmark / "reference.coco.json").read_text(encoding="utf-8"))
    images = {r["id"]: r for r in reference["images"]}
    refs = defaultdict(list)
    for a in reference["annotations"]:
        refs[a["image_id"]].append({"bbox": a["bbox"], "box": xywh_to_xyxy(a["bbox"]), "grade": a["icdas"]})
    labels = Labels.load(ROOT / "ml/configs/labels.yaml")
    pilots = load_runs(args.pilot, "pilot", pilot, sha(manifest_path), region_hashes, parser)
    remainders = load_runs(args.remainder, "remainder", remainder, sha(manifest_path), region_hashes, parser)
    if set(pilots) != set(TEACHERS) or not set(remainders) <= set(TEACHERS):
        parser.error("Both pilot teachers are required and remainder teachers must be valid")
    report = {"protocol": "Query-assigned boxes, NMS IoU 0.5, max 100; strict phrase metrics also reported",
              "images": {"pilot": len(pilot), "remainder": len(remainder)},
              "remainder_teachers": sorted(remainders), "coverage": {}, "teachers": {}}
    for scope, ids in (("pilot", pilot), ("remainder", remainder)):
        report["coverage"][scope] = {**{v: region_coverage(ids, images, refs, region_rows["dino"], v)
                                       for v in ("tiles", "halves")},
            **{f"{part}_{name}": region_coverage(ids, images, refs, region_rows[name], part)
               for name in TEACHERS for part in PARTS}}
    for name in TEACHERS:
        if set(pilots[name]) != set(VARIANTS):
            parser.error(f"Pilot {name} must include all variants")
        baseline = lines(args.baseline / f"{name}.jsonl")
        base_meta = json.loads((args.baseline / f"{name}.meta.json").read_text(encoding="utf-8"))
        if base_meta["manifest_sha256"] != sha(manifest_path) or base_meta["limit"] is not None:
            parser.error(f"{name} baseline metadata does not match")
        baselines = {v: {r["image_id"]: r for r in baseline if r["variant"] == v} for v in QUERIES if v in ("visual", "caries")}
        if any(set(r) != pilot | remainder for r in baselines.values()):
            parser.error(f"Incomplete {name} baseline")
        all_rows = {**baselines, **pilots[name]}
        results = {}
        for variant, rows in all_rows.items():
            metrics, preds = summarize(pilot, images, refs, rows, labels)
            threshold, tuned = choose_threshold(pilot, preds, refs)
            results[variant] = {"threshold": threshold, "pilot": {**metrics, "tuned_iou50": tuned}}
            remaining_rows = baselines.get(variant) or remainders.get(name, {}).get(variant)
            if remaining_rows:
                metrics, preds = summarize(remainder, images, refs, remaining_rows, labels)
                selected = at_threshold(preds, threshold)
                results[variant]["remainder"] = {**metrics, "tuned_iou50": operating_metrics(remainder, selected, refs, 0.5),
                                               "tuned_iou75": operating_metrics(remainder, selected, refs, 0.75)}
        order = ("visual", "spot", "hole", "chalk")
        prompt = max(order, key=lambda v: (results[v]["pilot"]["coco"]["ap50_95"],
                                            results[v]["pilot"]["coco"]["ap50"], -order.index(v)))
        report["teachers"][name] = {"selected_full_prompt": prompt, "variants": results}
    for part in PARTS:
        def quality(proposer, part=part):
            return statistics.mean(report["teachers"][t]["variants"][f"{part}_{proposer}_{q}"]["pilot"]["coco"]["ap50_95"]
                                   for t in TEACHERS for q in QUERIES)
        selected = max(TEACHERS, key=quality)
        report.setdefault("selected_proposer", {})[part] = selected
    report["selected_spatial_query"] = {}
    for strategy in ("tiles", "halves_dino"):
        def query_quality(query, strategy=strategy):
            return statistics.mean(report["teachers"][t]["variants"][f"{strategy}_{query}"]["pilot"]["coco"]["ap50_95"]
                                   for t in TEACHERS)
        report["selected_spatial_query"][strategy] = max(QUERIES, key=query_quality)
    if remainders:
        required = ({f"{p}_{report['selected_proposer'][p]}_{q}" for p in PARTS for q in QUERIES} |
                    {f"halves_dino_{report['selected_spatial_query']['halves_dino']}"})
        for name in remainders:
            required_prompt = report["teachers"][name]["selected_full_prompt"]
            if required_prompt != "visual":
                required_for_teacher = required | {required_prompt}
            else:
                required_for_teacher = required
            if not required_for_teacher <= set(remainders[name]):
                parser.error(f"{name} remainder lacks selected treatments: {required_for_teacher - set(remainders[name])}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Selected proposers:", report["selected_proposer"])
    print("Selected spatial queries:", report["selected_spatial_query"])
    print("Selected full prompts:", {n: r["selected_full_prompt"] for n, r in report["teachers"].items()})
    print("Saved", args.output)


if __name__ == "__main__":
    main()
