"""Validation-only review of image recognition, box matches and localization."""

import argparse
import hashlib
import html
import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageOps

from aidl_ml.detection import CLASSES
from aidl_ml.detection.agreement_split import validate_view
from aidl_ml.detection.calibration import dataset_hashes, score_thresholds
from aidl_ml.detection.data import SOURCE_SCOPES, sha
from aidl_ml.detection.diagnostics import font, match_boxes
from aidl_ml.detection.geometry import loose_pairs
from aidl_ml.detection.review import iou

FLOOR = .01
BASELINE = .25
COHORTS = ("fixed_match", "low_match", "center_only", "unmatched", "unknown", "missed")


def validation_view(dataset):
    config = yaml.safe_load(dataset.read_text(encoding="utf8"))
    root = Path(config["path"]).resolve()
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf8"))
    location = (root / config["val"]).resolve()
    paths = (sorted(location.iterdir()) if location.is_dir() else
             [Path(p).resolve() for p in location.read_text(encoding="utf8").splitlines() if p])
    rows = {}
    for path in paths:
        ident = path.stem
        if ident in rows or provenance[ident]["split"] != "valid":
            raise ValueError("Duplicate or non-validation image")
        rows[ident] = (path, provenance[ident])
    if not rows or len(config["names"]) != len(CLASSES) or list(config["names"]) != list(CLASSES):
        raise ValueError("Invalid validation view")
    return rows


def infer(dataset, checkpoint, output, device, batch):
    from ultralytics import YOLO

    validate_view(dataset)
    rows = validation_view(dataset)
    model = YOLO(str(checkpoint))
    if list(model.names.values()) != list(CLASSES):
        raise ValueError("Unexpected checkpoint classes")
    output.mkdir(parents=True, exist_ok=False)
    config = yaml.safe_load(dataset.read_text(encoding="utf8"))
    location = (Path(config["path"]) / config["val"]).resolve()
    seen = set()
    with (output / "predictions.jsonl").open("w", encoding="utf8") as stream:
        results = model.predict(str(location), stream=True, device=device, batch=batch, imgsz=640, conf=FLOOR,
                                iou=.5, max_det=1000, agnostic_nms=False, augment=False,
                                verbose=False, save=False)
        for result in results:
            ident = Path(result.path).stem
            if ident not in rows or ident in seen:
                raise ValueError("Unexpected prediction")
            seen.add(ident)
            boxes = [{"target": CLASSES[int(c)], "box": b, "score": float(s)} for c, b, s in
                     zip(result.boxes.cls.tolist(), result.boxes.xyxyn.tolist(), result.boxes.conf.tolist())]
            stream.write(json.dumps({"image_id": ident, "boxes": boxes}) + "\n")
    if seen != set(rows):
        raise ValueError("Incomplete inference")
    (output / "run.json").write_text(json.dumps({
        "split": "val", "checkpoint_sha256": sha(checkpoint), "dataset_sha256": sha(dataset),
        "predictions_sha256": sha(output / "predictions.jsonl"), "floor": FLOOR, "imgsz": 640,
        "nms_iou": .5, "max_det": 1000, "device": device, "batch": batch,
    }, indent=2), encoding="utf8")


def compare(annotations, predictions, scope):
    strict, up, ua = match_boxes(annotations, predictions)
    loose = loose_pairs(annotations, predictions, up, ua)
    paired_p = {p["prediction"] for p in loose}
    paired_a = {p["annotation"] for p in loose}
    counts = defaultdict(Counter)
    for a in annotations:
        counts[a["target"]]["references"] += 1
    for p in predictions:
        counts[p["target"]]["predictions"] += 1
    for ai, pi, overlap in strict:
        counts[annotations[ai]["target"]]["strict_matches"] += 1
    for pair in loose:
        cls = annotations[pair["annotation"]]["target"]
        counts[cls]["center_extra"] += 1
        counts[cls]["mutual_center_extra"] += int(
            pair["prediction_center_in_reference"] and pair["reference_center_in_prediction"])
        counts[cls]["oversized_center_extra"] += int(pair["area_ratio"] > 2)
    for pi in up:
        p = predictions[pi]
        cls = p["target"]
        if cls not in scope:
            counts[cls]["unmatched_out_of_scope"] += 1
        other = [(iou(p["box"], a["box"]), a["target"]) for a in annotations if a["target"] != cls]
        overlap, target = max(other, default=(0, None))
        if overlap >= .5:
            counts[cls]["other_class_overlap"] += 1
            counts[cls]["overlap_with/" + target] += 1
    return counts, strict, loose, set(up) - paired_p, set(ua) - paired_a


def summarize(counts):
    result = dict(counts)
    p, r, m = counts["predictions"], counts["references"], counts["strict_matches"]
    scoped = p - counts["unmatched_out_of_scope"]
    result.update(strict_precision=m / p if p else None,
                  scoped_strict_precision=m / scoped if scoped else None,
                  strict_recall=m / r if r else None,
                  center_recall=(m + counts["center_extra"]) / r if r else None)
    return result


def choose(candidates, limit, seed=42):
    """Prefer distinct photos and sources within each class and cohort."""
    ordered = sorted(candidates, key=lambda x: (
        x["cohort"] in ("unmatched", "unknown") and x.get("score", 0) >= BASELINE,
        hashlib.sha256(f'{seed}:{x["id"]}:{x["class"]}:{x["cohort"]}:{x["index"]}'.encode()).digest()))
    selected, images, sources = [], set(), set()
    for diverse in (True, False):
        for item in ordered:
            if len(selected) >= limit:
                return selected
            if item["id"] in images or (diverse and item["source"] in sources):
                continue
            selected.append(item)
            images.add(item["id"])
            sources.add(item["source"])
    return selected


def added_counts(annotations, predictions, scope, strict, loose):
    """Break down F2-only boxes using the same one-to-one matches as the audit."""
    matched = {pi for _, pi, _ in strict}
    centered = {pair["prediction"] for pair in loose}
    counts = defaultdict(Counter)
    for pi, p in enumerate(predictions):
        if p["score"] >= BASELINE:
            continue
        cls = p["target"]
        c = counts[cls]
        c["added_boxes"] += 1
        same = [a for a in annotations if a["target"] == cls]
        if pi in matched:
            c["strict_match"] += 1
        elif pi in centered:
            c["center_only"] += 1
        elif same:
            c["unmatched_with_class_reference"] += 1
            c["duplicate_iou50"] += any(iou(p["box"], a["box"]) >= .5 for a in same)
        elif cls in scope:
            c["no_reference_in_assumed_scope"] += 1
        else:
            c["unknown"] += 1
        if any(a["target"] != cls and iou(p["box"], a["box"]) >= .5 for a in annotations):
            c["overlap_other_class"] += 1
    return counts


def reference_counts(annotations, strict, loose):
    """Attribute reference recall to the source recorded on each merged box."""
    counts = defaultdict(Counter)
    for a in annotations:
        counts[a["source"], a["target"]]["references"] += 1
    for ai, _, _ in strict:
        a = annotations[ai]
        counts[a["source"], a["target"]]["strict_matches"] += 1
    for pair in loose:
        a = annotations[pair["annotation"]]
        counts[a["source"], a["target"]]["center_extra"] += 1
    return counts


def render_card(path, item, annotations, predictions):
    with Image.open(path) as image:
        image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    w, h = image.size
    def box(coords, color, width):
        draw.rectangle(tuple(v * (w if i % 2 == 0 else h) for i, v in enumerate(coords)),
                       outline=color, width=max(1, round(w * width)))
    for a in annotations:
        if a["target"] == item["class"]:
            box(a["box"], "#63a77b", .002)
    if item.get("annotation") is not None:
        box(annotations[item["annotation"]]["box"], "#35df79", .006)
    if item.get("prediction") is not None:
        box(predictions[item["prediction"]]["box"], "#ffae43", .006)
    thumb = ImageOps.contain(image, (460, 270))
    card = Image.new("RGB", (480, 355), "#182332")
    card.paste(thumb, ((480 - thumb.width) // 2, (270 - thumb.height) // 2))
    d = ImageDraw.Draw(card)
    d.text((8, 274), f'{item["class"]} | {item["cohort"]}', fill="white", font=font(18))
    d.text((8, 297), item["detail"][:62], fill="#c5d1df", font=font(15))
    d.text((8, 320), (item["source"] + " | " + item["id"][:16])[:60], fill="#c5d1df", font=font(14))
    return card


def analyze(dataset, checkpoint, run_dir, output, per_group=4):
    if per_group < 1:
        raise ValueError("Sample size must be positive")
    validate_view(dataset)
    run = json.loads((run_dir / "run.json").read_text(encoding="utf8"))
    if (run["split"] != "val" or run["checkpoint_sha256"] != sha(checkpoint)
            or run["dataset_sha256"] != sha(dataset)
            or run["predictions_sha256"] != sha(run_dir / "predictions.jsonl")):
        raise ValueError("Inference inputs changed")
    rows = validation_view(dataset)
    frozen = json.loads(Path("ml/results/detection_calibration_v1/frozen.json").read_text(encoding="utf8"))
    if frozen["checkpoint_sha256"] != sha(checkpoint):
        raise ValueError("Thresholds belong to another checkpoint")
    if frozen["dataset_hashes"] != dataset_hashes(dataset):
        raise ValueError("Validation view differs from the frozen calibration view")
    thresholds = frozen["thresholds"]
    output.mkdir(parents=True, exist_ok=False)
    totals = {mode: defaultdict(Counter) for mode in ("fixed", "f2")}
    sources = {mode: defaultdict(lambda: defaultdict(Counter)) for mode in totals}
    reference_sources = {mode: defaultdict(Counter) for mode in totals}
    candidates = defaultdict(list)
    predictions_by_id = {}
    added = defaultdict(Counter)
    image_records = []
    with (run_dir / "predictions.jsonl").open(encoding="utf8") as stream:
        for record in map(json.loads, stream):
            ident, raw = record["image_id"], record["boxes"]
            if ident not in rows or ident in predictions_by_id:
                raise ValueError("Unexpected validation record")
            row = rows[ident][1]
            anns, scope = row["source_annotations"], set(row["coverage_assumed"])
            predictions_by_id[ident] = raw
            maxima = {}
            for p in raw:
                maxima[p["target"]] = max(maxima.get(p["target"], 0), p["score"])
            image_records.append({"image_id": ident, "positive_classes": sorted({a["target"] for a in anns}),
                                  "coverage_assumed": sorted(scope), "max_scores": maxima})
            for mode in totals:
                preds = [p for p in raw if p["score"] >= (BASELINE if mode == "fixed" else thresholds[p["target"]])]
                counts, strict, loose, up, ua = compare(anns, preds, scope)
                for key, c in reference_counts(anns, strict, loose).items():
                    reference_sources[mode][key].update(c)
                for cls, c in counts.items():
                    totals[mode][cls].update(c)
                # Source subsets overlap and use merged references in source scope.
                for source in row["sources"]:
                    allowed = set(SOURCE_SCOPES.get(source, []))
                    for cls in allowed:
                        sources[mode][source][cls].update(counts[cls])
                if mode != "f2":
                    continue
                for cls, c in added_counts(anns, preds, scope, strict, loose).items():
                    added[cls].update(c)
                def add(cls, cohort, index, ai=None, pi=None, overlap=None):
                    a = anns[ai] if ai is not None else None
                    p = preds[pi] if pi is not None else None
                    source = a["source"] if a else "+".join(row["sources"])
                    detail = (f'score {p["score"]:.3f}' if p else "reference missed")
                    if overlap is not None:
                        detail += f' | IoU {overlap:.2f}'
                    item = {"id": ident, "class": cls, "cohort": cohort, "index": index,
                            "source": source, "annotation": ai, "prediction": pi,
                            "detail": detail, "overlap": overlap, "score": p["score"] if p else None}
                    candidates[cls, cohort].append(item)
                for ai, pi, overlap in strict:
                    p = preds[pi]
                    add(p["target"], "fixed_match" if p["score"] >= BASELINE else "low_match",
                        pi, ai, pi, overlap)
                for pair in loose:
                    ai, pi = pair["annotation"], pair["prediction"]
                    add(preds[pi]["target"], "center_only", pi, ai, pi, pair["iou"])
                for pi in up:
                    cls = preds[pi]["target"]
                    cohort = ("unmatched" if cls in scope else "unknown")
                    add(cls, cohort, pi, pi=pi)
                    item = candidates[cls, cohort][-1]
                    same = [iou(preds[pi]["box"], a["box"]) for a in anns if a["target"] == cls]
                    other = [(iou(preds[pi]["box"], a["box"]), a["target"])
                             for a in anns if a["target"] != cls]
                    overlap, target = max(other, default=(0, None))
                    item["detail"] += f' | class IoU {max(same):.2f}' if same else ' | no class reference'
                    if overlap >= .5:
                        item["detail"] += f' | overlaps {target}'
                for ai in ua:
                    add(anns[ai]["target"], "missed", ai, ai=ai)
    if set(predictions_by_id) != set(rows):
        raise ValueError("Incomplete validation predictions")

    selected, cards = [], defaultdict(list)
    for cls in CLASSES:
        for cohort in COHORTS:
            for item in choose(candidates[cls, cohort], per_group):
                ident = item["id"]
                row = rows[ident][1]
                # Recreate the F2-filtered prediction indices used by compare.
                preds = [p for p in predictions_by_id[ident] if p["score"] >= thresholds[p["target"]]]
                card = render_card(rows[ident][0], item, row["source_annotations"], preds)
                cards[cls, cohort].append(card)
                selected.append(item)
    links = []
    for (cls, cohort), images in cards.items():
        name = f"{cls}_{cohort}"
        for start in range(0, len(images), 6):
            sheet = Image.new("RGB", (960, 32 + ((min(6, len(images) - start) + 1) // 2) * 355), "#101827")
            ImageDraw.Draw(sheet).text((8, 8), f"{cls} | {cohort} | green reference, orange prediction",
                                      fill="white", font=font(18))
            for j, card in enumerate(images[start:start + 6]):
                sheet.paste(card, ((j % 2) * 480, 32 + (j // 2) * 355))
            filename = f"{name}_{start // 6 + 1}.jpg"
            sheet.save(output / filename, quality=92)
            links.append((name, filename))
    figures = "".join(f'<figure><a href="{f}"><img loading="lazy" src="{f}"></a>'
                      f'<figcaption>{html.escape(n)}</figcaption></figure>' for n, f in links)
    (output / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>Localization review</title>'
        '<style>body{font:15px system-ui}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr))}'
        'img{width:100%}figure{margin:8px}</style><h1>Validation localization review</h1>'
        '<p>Green: same-class references. Bright green: selected reference. Orange: selected prediction. '
        'Other predictions are hidden for clarity.</p>'
        f'<main>{figures}</main>', encoding="utf8")
    report = {"split": "val", "images": len(rows), "run": run, "thresholds": thresholds,
              "strict_iou": .5, "sample_per_class_cohort": per_group, "sample_seed": 42,
              "sample_cards": len(selected), "unique_sample_images": len({s["id"] for s in selected}),
              "candidate_counts": {f"{c}/{g}": len(candidates[c, g]) for c in CLASSES for g in COHORTS},
              "added_f2_boxes": {c: dict(added[c]) for c in CLASSES},
              "reference_sources": {mode: {
                  source: {cls: dict(c) for (s, cls), c in groups.items() if s == source}
                  for source in sorted({s for s, _ in groups})} for mode, groups in reference_sources.items()},
              "image_level": {"fixed": score_thresholds(image_records, dict.fromkeys(CLASSES, BASELINE)),
                              "f2": score_thresholds(image_records, thresholds)},
              "modes": {mode: {"classes": {c: summarize(v[c]) for c in CLASSES},
                         "overall": summarize(sum(v.values(), Counter())),
                         "sources": {s: {c: summarize(n) for c, n in groups.items()}
                                     for s, groups in sources[mode].items()}} for mode, v in totals.items()},
              "limitations": ["Strict matches use greedy same-class IoU >= 0.50.",
                  "Center matches are additional same-class pairs and can reward oversized boxes.",
                  "Unmatched predictions can be unannotated findings. Out-of-scope unmatched predictions are unknown.",
                  "Source subsets overlap. Counts are box-level and use merged references.",
                  "Sample cards are stratified and may repeat images across groups."]}
    (output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    (output / "sample.json").write_text(json.dumps(selected, indent=2), encoding="utf8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("infer")
    run.add_argument("--device", default="0")
    run.add_argument("--batch", type=int, default=16)
    run.add_argument("--output", type=Path, required=True)
    review = sub.add_parser("analyze")
    review.add_argument("--run", type=Path, required=True)
    review.add_argument("--output", type=Path, required=True)
    review.add_argument("--per-group", type=int, default=4)
    for command in (run, review):
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--data", type=Path, default=Path("data/detection/v3_family_agreement/dataset.yaml"))
    args = parser.parse_args()
    if args.command == "infer":
        infer(args.data, args.checkpoint, args.output, args.device, args.batch)
    else:
        result = analyze(args.data, args.checkpoint, args.run, args.output, args.per_group)
        print(json.dumps({m: v["overall"] for m, v in result["modes"].items()}, indent=2))


if __name__ == "__main__":
    main()
