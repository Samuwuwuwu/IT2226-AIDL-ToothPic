"""Create local contact sheets showing anatomy crops and second-pass detections."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from create_visual_audit import card, save_sheet
from evaluate_hibogi_benchmark import operating_metrics
from evaluate_hibogi_spatial import at_threshold, ranked
from run_hibogi_spatial import lines

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

from aidl_ml.annotation.schemas import xywh_to_xyxy
from aidl_ml.datasets.manifest import ImageStore


def clipped_references(refs, bounds):
    x1, y1, x2, y2 = bounds
    result = []
    for ref in refs:
        a, b, c, d = ref["box"]
        box = max(a, x1), max(b, y1), min(c, x2), min(d, y2)
        if box[2] > box[0] and box[3] > box[1]:
            result.append(box)
    return result


def detection_card(image, name, variant, data, metrics, image_id, refs):
    boxes = at_threshold(ranked(data[variant], {image_id}), metrics[variant]["threshold"])[image_id]
    m = operating_metrics({image_id}, {image_id: boxes}, refs, 0.5)
    return card(image, f"{name} {variant}", [p["box"] for p in boxes[:5]],
                detail=f"Top 5 of {len(boxes)} | TP {m['tp']} FP {m['fp']} FN {m['fn']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--dino-regions", type=Path, required=True)
    parser.add_argument("--florence-regions", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--pilot", action="append", required=True, metavar="TEACHER=PATH")
    parser.add_argument("--remainder", action="append", default=[], metavar="TEACHER=PATH")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Use a new or empty output directory")
    manifest = json.loads((args.benchmark / "manifest.json").read_text(encoding="utf-8"))["images"]
    reference = json.loads((args.benchmark / "reference.coco.json").read_text(encoding="utf-8"))
    refs = defaultdict(list)
    for a in reference["annotations"]:
        refs[a["image_id"]].append({"box": xywh_to_xyxy(a["bbox"]), "grade": a["icdas"]})
    report = json.loads(args.report.read_text(encoding="utf-8"))
    regions = {name: {r["image_id"]: r for r in lines(path)} for name, path in
               (("dino", args.dino_regions), ("florence", args.florence_regions))}
    runs = {"pilot": {}, "remainder": {}}
    for scope, specs in (("pilot", args.pilot), ("remainder", args.remainder)):
        for spec in specs:
            name, sep, path = spec.partition("=")
            if not sep or name not in ("dino", "florence"):
                parser.error("Use dino=PATH and florence=PATH")
            rows = defaultdict(dict)
            for row in lines(Path(path)):
                rows[row["variant"]][row["image_id"]] = row
            ids = {r["id"] for r in manifest if r["pilot"] == (scope == "pilot")}
            for variant in ("visual", "caries"):
                rows[variant] = {r["image_id"]: r for r in lines(args.baseline / f"{name}.jsonl")
                                 if r["variant"] == variant and r["image_id"] in ids}
            runs[scope][name] = rows
    chosen, rng = [], random.Random(42)
    for scope in ("pilot", "remainder"):
        if not runs[scope]:
            continue
        for cohort in ("drive", "mild", "d0"):
            ids = sorted(r["id"] for r in manifest if r["cohort"] == cohort and r["pilot"] == (scope == "pilot"))
            chosen.extend((scope, i, f"{cohort} seeded sample") for i in rng.sample(ids, min(1, len(ids))))
    proposer = report["selected_proposer"]
    variant = f"mouth_{proposer['mouth']}_visual"
    threshold = report["teachers"]["dino"]["variants"][variant]["threshold"]
    error_scope = "remainder" if "dino" in runs["remainder"] else "pilot"
    rows = runs[error_scope]["dino"][variant]
    ids = set(rows) - {i for _, i, _ in chosen}
    predictions = at_threshold(ranked(rows, ids), threshold)

    def error(i):
        m = operating_metrics({i}, predictions, refs, 0.5)
        return m["fp"] + m["fn"], -i

    chosen.extend((error_scope, i, "high DINO mouth error") for i in sorted(ids, key=error, reverse=True)[:2])
    by_id = {r["id"]: r for r in manifest}
    args.output.mkdir(parents=True, exist_ok=True)
    with ImageStore(args.benchmark / "images.zip") as store:
        for name in ("dino", "florence"):
            directory = args.output / name
            directory.mkdir(exist_ok=True)
            links = []
            for scope, image_id, reason in chosen:
                if name not in runs[scope]:
                    continue
                data = runs[scope][name]
                metrics = report["teachers"][name]["variants"]
                selected = report["teachers"][name]["selected_full_prompt"]
                with store.image(by_id[image_id]["file_name"]) as image:
                    cards = [card(image, f"#{image_id} reference", [r["box"] for r in refs[image_id]],
                                  detail=f"{scope} | {reason}")]

                    for v in ("visual", "caries", "tiles_visual", "tiles_caries", "halves_dino_visual", "halves_dino_caries"):
                        if v in data:
                            cards.append(detection_card(image, name, v, data, metrics, image_id, refs))
                    for part in ("mouth", "tooth"):
                        p = proposer[part]
                        crops = regions[p][image_id][part]
                        cards.append(card(image, f"{p} {part} crops", [r["bounds"] for r in crops],
                                          detail=f"{len(crops)} anatomy crops"))
                        for q in ("visual", "caries"):
                            cards.append(detection_card(image, name, f"{part}_{p}_{q}", data, metrics, image_id, refs))
                        if crops:
                            bounds = tuple(crops[0]["bounds"])
                            cards.append(card(image, f"First {part} crop reference", clipped_references(refs[image_id], bounds),
                                              detail="Reference boxes clipped to crop", zoom=bounds))
                            v = f"{part}_{p}_visual"
                            boxes = at_threshold(ranked(data[v], {image_id}), metrics[v]["threshold"])[image_id]
                            cards.append(card(image, f"{name} on first {part} crop",
                                              [b["box"] for b in boxes if b.get("crop_index") == 0][:5],
                                              detail="Second-pass visual query", zoom=bounds))
                    if selected not in ("visual", "caries") and selected in data:
                        cards.append(detection_card(image, name, selected, data, metrics, image_id, refs))
                    filename = f"{scope}_{image_id}.png"
                    save_sheet(directory / filename, cards, 4)
                    links.append(f'<p>{scope} #{image_id} - {reason}</p><img src="{filename}" alt="Box comparison">')
            (directory / "index.html").write_text(
                '<!doctype html><meta charset="utf-8"><title>Anatomy crop review</title>'
                '<style>body{font:16px system-ui;background:#171c22;color:#eee;margin:2rem}'
                'img{width:100%;max-width:1920px}</style>'
                f'<h1>{name} anatomy crop review</h1><p>Top five proposals at pilot-selected thresholds.</p>'
                + "".join(links), encoding="utf-8")
    print(f"Saved review comparisons to {args.output}")


if __name__ == "__main__":
    main()
