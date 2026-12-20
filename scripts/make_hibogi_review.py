"""Create local contact sheets for a fixed sample and teacher disagreements."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from create_visual_audit import card, save_sheet
from evaluate_hibogi_benchmark import operating_metrics, select_predictions

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

from aidl_ml.annotation.schemas import xywh_to_xyxy
from aidl_ml.datasets.manifest import ImageStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--dino", type=Path, required=True)
    parser.add_argument("--florence", type=Path, required=True)
    parser.add_argument("--variant", choices=["caries", "visual"], default="caries")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory must be new or empty")
    manifest = json.loads((args.benchmark / "manifest.json").read_text(encoding="utf-8"))["images"]
    reference = json.loads((args.benchmark / "reference.coco.json").read_text(encoding="utf-8"))
    refs = defaultdict(list)
    for a in reference["annotations"]:
        refs[a["image_id"]].append({"box": xywh_to_xyxy(a["bbox"]), "grade": a["icdas"]})
    runs = {}
    for name, path in (("dino", args.dino), ("florence", args.florence)):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        runs[name] = {r["image_id"]: r["predictions"] for r in rows if r["variant"] == args.variant}
        if set(runs[name]) != {r["id"] for r in manifest}:
            parser.error(f"Incomplete {name} run")
    predicted = {name: {i: select_predictions(p, "query_all", 0.25 if name == "dino" else 0.0)
                        for i, p in rows.items()} for name, rows in runs.items()}
    rng = random.Random(42)
    chosen = []
    for cohort in ("drive", "mild", "d0"):
        candidates = sorted(r["id"] for r in manifest if r["cohort"] == cohort)
        chosen.extend((i, "seeded sample") for i in rng.sample(candidates, min(4, len(candidates))))
    used = {i for i, _ in chosen}
    for name in ("dino", "florence"):
        def error(i, teacher=name):
            m = operating_metrics({i}, predicted[teacher], refs, 0.5)
            return m["fp"] + m["fn"], -i

        worst = sorted((r["id"] for r in manifest if r["id"] not in used), key=error, reverse=True)[:4]
        chosen.extend((i, f"high {name} box error") for i in worst)
        used.update(worst)
    by_id = {r["id"]: r for r in manifest}
    args.output.mkdir(parents=True, exist_ok=True)
    links, cards = [], []
    with ImageStore(args.benchmark / "images.zip") as store:
        for index, (image_id, reason) in enumerate(chosen, 1):
            item = by_id[image_id]
            with store.image(item["file_name"]) as image:
                boxes = [r["box"] for r in refs[image_id]]
                cards.append(card(image, f"#{image_id} reference", boxes,
                                  detail=f"{item['cohort']} | {reason} | {len(boxes)} boxes"))
                for name in ("dino", "florence"):
                    preds = predicted[name][image_id]
                    metric = operating_metrics({image_id}, predicted[name], refs, 0.5)
                    detail = (f"{len(preds)} boxes, top 5 shown | TP {metric['tp']} "
                              f"FP {metric['fp']} FN {metric['fn']} at IoU 0.5")
                    cards.append(card(image, f"#{image_id} {name}", [p["box"] for p in preds[:5]], detail=detail))
            if index % 2 == 0 or index == len(chosen):
                filename = f"sheet_{(index + 1) // 2:02d}.png"
                save_sheet(args.output / filename, cards, 3)
                links.append(f'<p><a href="{filename}">{filename}</a></p><img src="{filename}" alt="Box comparison">')
                cards = []
    (args.output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>HI Bogi review</title>'
        '<style>body{font:16px system-ui;background:#171c22;color:#eee;margin:2rem}img{width:100%;max-width:1440px}'
        'a{color:#8ed6ff}</style><h1>HI Bogi box review</h1>'
        f'<p>Prompt variant: {args.variant}. References are D1-D6 source boxes. '
        'DINO uses score >= 0.25. Florence uses all emitted boxes. '
        'Only the top five predictions are drawn. The first 12 images are seeded samples and the rest have high box error.</p>'
        + "".join(links), encoding="utf-8")
    print(f"Created {len(chosen)} review comparisons in {args.output}")


if __name__ == "__main__":
    main()
