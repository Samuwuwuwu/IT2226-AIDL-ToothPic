"""Compare frozen training labels and saved validation predictions by source."""

import argparse
import csv
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from aidl_ml.detection import CLASSES
from aidl_ml.detection.checkpoint_provenance import verify_checkpoint
from aidl_ml.detection.data import sha
from aidl_ml.detection.dataset_export import OFFICIAL_LOCK, OFFICIAL_ROOT
from aidl_ml.detection.diagnostics import match_boxes
from aidl_ml.detection.family_merge import same_region
from aidl_ml.detection.geometry import area, loose_pairs, quantile
from aidl_ml.detection.review import iou


def reference_outcomes(annotations, predictions):
    """Keep one outcome per reference using the existing matching rules."""
    strict, up, ua = match_boxes(annotations, predictions, 0.5)
    loose = loose_pairs(annotations, predictions, up, ua)
    strict_ids = {ai for ai, _, _ in strict}
    center_ids = strict_ids | {pair["annotation"] for pair in loose}
    predicted = {p["target"] for p in predictions}
    result = []
    for ai, a in enumerate(annotations):
        other = [(iou(a["box"], p["box"]), pi) for pi, p in enumerate(predictions)
                 if p["target"] != a["target"]]
        overlap, pi = max(other, default=(0, None))
        wrong = predictions[pi]["target"] if ai not in strict_ids and overlap >= 0.5 else ""
        result.append({"strict": ai in strict_ids, "center": ai in center_ids,
                       "class_in_photo": a["target"] in predicted, "other_class": wrong})
    return result


def label_overlaps(rows):
    """Count overlapping different-class targets on the same exported photo."""
    photos = defaultdict(list)
    for row in rows:
        photos[row["id"]].append(row)
    pairs = defaultdict(lambda: {"strict": [], "contained": [], "identical": []})
    order = {cls: i for i, cls in enumerate(CLASSES)}
    for ident, boxes in photos.items():
        for i, a in enumerate(boxes):
            for b in boxes[i + 1:]:
                if a["class"] == b["class"] or not same_region(a["box"], b["box"]):
                    continue
                first, second = sorted((a, b), key=lambda r: order[r["class"]])
                key = first["class"], second["class"], first["source"], second["source"]
                kind = "strict" if iou(a["box"], b["box"]) >= 0.5 else "contained"
                pairs[key][kind].append(ident)
                if a["box"] == b["box"]:
                    pairs[key]["identical"].append(ident)
    return [{"class_a": a, "class_b": b, "source_a": sa, "source_b": sb,
             "strict_pairs": len(v["strict"]), "strict_photos": len(set(v["strict"])),
             "contained_pairs": len(v["contained"]), "contained_photos": len(set(v["contained"])),
             "identical_pairs": len(v["identical"]), "identical_photos": len(set(v["identical"]))}
            for (a, b, sa, sb), v in sorted(pairs.items())]


def source_comparison(rows, source, minimum=5, overlap_target=None):
    """Standardize source and remaining references on their shared size bands."""
    a = [r for r in rows if r["source"] == source]
    b = [r for r in rows if r["source"] != source]
    if not a or not b:
        return None
    bands_a, bands_b = defaultdict(list), defaultdict(list)
    for r in a:
        bands_a[r["band"]].append(r)
    for r in b:
        bands_b[r["band"]].append(r)
    shared = [k for k in sorted(bands_a.keys() & bands_b.keys())
              if len(bands_a[k]) >= minimum and len(bands_b[k]) >= minimum]
    weights = {k: min(len(bands_a[k]), len(bands_b[k])) for k in shared}
    result = {"source_boxes": len(a), "other_boxes": len(b), "shared_bands": len(shared),
              "source_in_shared_bands": sum(len(bands_a[k]) for k in shared),
              "other_in_shared_bands": sum(len(bands_b[k]) for k in shared)}
    metrics = ("strict", "center") if overlap_target is None else ("overlap",)
    for metric in metrics:
        def value(row, metric=metric):
            return row[metric] if overlap_target is None else row["other_class"] == overlap_target

        result["raw_source_" + metric] = sum(value(r) for r in a) / len(a)
        result["raw_other_" + metric] = sum(value(r) for r in b) / len(b)
        for name, groups in (("source", bands_a), ("other", bands_b)):
            result["adjusted_" + name + "_" + metric] = (
                sum(weights[k] * sum(value(r) for r in groups[k]) / len(groups[k]) for k in shared)
                / sum(weights.values()) if weights else None)
    return result


def assign_bands(rows):
    """Use pooled validation area quartiles within each class for description."""
    by_class = defaultdict(list)
    for row in rows:
        by_class[row["class"]].append(row)
    edges = {}
    for cls, items in by_class.items():
        sizes = [r["area"] for r in items]
        edges[cls] = [quantile(sizes, q) for q in (0.25, 0.5, 0.75)]
        for row in items:
            row["band"] = bisect_right(edges[cls], row["area"])
    return by_class, edges


def summarize_group(train, valid):
    def image_count(rows):
        return len({r["id"] for r in rows})

    def median_area(rows):
        return median(r["area"] for r in rows) if rows else None

    return {"train_photos": image_count(train), "train_boxes": len(train),
            "train_median_area": median_area(train), "valid_photos": image_count(valid),
            "valid_boxes": len(valid), "valid_median_area": median_area(valid),
            "valid_photos_with_class_prediction": len({r["id"] for r in valid if r["class_in_photo"]}),
            "strict_matches": sum(r["strict"] for r in valid),
            "center_matches": sum(r["center"] for r in valid),
            "other_class_overlaps": sum(bool(r["other_class"]) for r in valid)}


def read_predictions(review, root, checkpoint):
    summary = json.loads((review / "summary.json").read_text(encoding="utf8"))
    export = json.loads((root / "export.json").read_text(encoding="utf8"))
    lock = json.loads(OFFICIAL_LOCK.read_text(encoding="utf8"))
    provenance = verify_checkpoint(checkpoint)
    if (summary["split"] != "val" or summary["confidence"] != 0.25 or summary["match_iou"] != 0.5
            or summary["checkpoint_sha256"] != provenance["checkpoint_sha256"]
            or summary["manifest_sha256"] != lock["manifest_sha256"]
            or sha(root / "manifest.jsonl") != lock["manifest_sha256"]
            or sha(root / "provenance.json") != export["files_sha256"]["provenance.json"]
            or sha(review / "predictions.jsonl") != summary["predictions_sha256"]):
        raise ValueError("Saved validation predictions or frozen inputs differ")
    predictions = {}
    with (review / "predictions.jsonl").open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            if row["image_id"] in predictions:
                raise ValueError("Duplicate validation prediction")
            predictions[row["image_id"]] = row["boxes"]
    return predictions, summary


def read_inputs(review, root, checkpoint):
    predictions, summary = read_predictions(review, root, checkpoint)
    train, valid, seen = [], [], set()
    with (root / "manifest.jsonl").open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            if row.get("status") != "accepted" or row.get("split") not in {"train", "valid"}:
                continue
            ident, annotations = row["image_id"], row["annotations"]
            if row["split"] == "valid":
                if ident not in predictions or ident in seen:
                    raise ValueError("Missing or duplicate validation photo")
                seen.add(ident)
                outcomes = reference_outcomes(annotations, predictions[ident])
            else:
                outcomes = [{} for _ in annotations]
            dest = train if row["split"] == "train" else valid
            for a, outcome in zip(annotations, outcomes):
                dest.append({"id": ident, "class": a["target"], "source": a["source"],
                             "mapping": a.get("mapping", ""), "label": a.get("original_label", ""),
                             "box": a["box"], "area": area(a["box"]), **outcome})
    if seen != set(predictions) or len(seen) != summary["validation_photos"]:
        raise ValueError("Validation population does not match saved predictions")
    settings = {k: summary[k] for k in ("checkpoint_sha256", "manifest_sha256", "predictions_sha256",
                                       "confidence", "nms_iou", "match_iou", "imgsz")}
    return train, valid, settings


def paired_geometry(annotations, predictions):
    """Compare source and merged boxes for the same targets on one photo."""
    by_source = defaultdict(list)
    for annotation in annotations:
        evidence = defaultdict(list)
        for item in annotation.get("merged_from", []):
            source = item.get("source")
            if (source not in (None, "school", "school_pseudo") and item.get("kind") != "pseudo"
                    and item.get("target") == annotation["target"]):
                evidence[source].append(item)
        for source, candidates in evidence.items():
            original = max(candidates, key=lambda a: iou(a["box"], annotation["box"]))
            by_source[source].append((annotation, original))
    results = defaultdict(Counter)
    for source, pairs in by_source.items():
        merged = reference_outcomes([a for a, _ in pairs], predictions)
        original = reference_outcomes([b for _, b in pairs], predictions)
        for (a, _), m, o in zip(pairs, merged, original):
            counts = results[source, a["target"]]
            counts["targets"] += 1
            for metric in ("strict", "center"):
                counts["merged_" + metric] += int(m[metric])
                counts["source_" + metric] += int(o[metric])
                counts["source_only_" + metric] += int(o[metric] and not m[metric])
                counts["merged_only_" + metric] += int(m[metric] and not o[metric])
    return results


def run_paired_geometry(review, root, checkpoint, output):
    predictions, summary = read_predictions(review, root, checkpoint)
    counts, seen = defaultdict(Counter), set()
    with (root / "manifest.jsonl").open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            if row.get("status") != "accepted" or row.get("split") != "valid":
                continue
            ident = row["image_id"]
            if ident not in predictions or ident in seen:
                raise ValueError("Missing or duplicate validation photo")
            seen.add(ident)
            for key, values in paired_geometry(row["annotations"], predictions[ident]).items():
                counts[key].update(values)
    if seen != set(predictions) or len(seen) != summary["validation_photos"]:
        raise ValueError("Validation population does not match saved predictions")
    rows = [{"source": source, "class": cls, **values} for (source, cls), values in sorted(counts.items())]
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "paired_geometry.csv", rows)
    (output / "settings.json").write_text(json.dumps({
        "checkpoint_sha256": summary["checkpoint_sha256"], "manifest_sha256": summary["manifest_sha256"],
        "predictions_sha256": summary["predictions_sha256"], "confidence": 0.25, "match_iou": 0.5,
        "notes": "Same photo and same merged target per source. One-to-one matching is repeated for each "
                 "reference geometry. Sources may overlap. Related evidence and pseudo-labels are excluded. "
                 "Center matches can reward oversized boxes."
    }, indent=2) + "\n", encoding="utf8")
    return rows


def pilot_checkpoint(run, manifest_sha):
    """Verify a local pilot's selected weights against its saved run metadata."""
    checkpoint = run / "weights" / "best.pt"
    reports = list(run.glob("*_metrics.json"))
    if len(reports) == 1:
        report = json.loads(reports[0].read_text(encoding="utf8"))
        expected = report["checkpoint_sha256"]
    elif not reports and (run / "experiment.json").is_file():
        report = json.loads((run / "experiment.json").read_text(encoding="utf8"))
        expected = report["checkpoints"]["best.pt"]["checkpoint_sha256"]
    else:
        raise ValueError(f"Missing or ambiguous pilot metadata: {run}")
    if report["manifest_sha256"] != manifest_sha or sha(checkpoint) != expected:
        raise ValueError(f"Pilot weights or dataset changed: {run}")
    return checkpoint, expected


def compare_pilot_sources(pilots, root, output, device="0", batch=16):
    """Score each pilot on the same validation targets and source attribution."""
    from aidl_ml.detection.dataset_export import validate_export
    from aidl_ml.detection.label_harmonization import LOCAL_CLASSES
    from ultralytics import YOLO

    validate_export(root)
    manifest_sha = sha(root / "manifest.jsonl")
    references = {}
    with (root / "manifest.jsonl").open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            if row.get("status") == "accepted" and row.get("split") == "valid":
                references[row["image_id"]] = row["annotations"]
    output.mkdir(parents=True, exist_ok=False)
    rows, settings = [], {}
    for name, run in pilots.items():
        checkpoint, fingerprint = pilot_checkpoint(run, manifest_sha)
        model = YOLO(str(checkpoint))
        classes = list(model.names.values())
        if classes not in (list(CLASSES), list(LOCAL_CLASSES)):
            raise ValueError(f"Unexpected pilot classes: {name}")
        counts, seen = defaultdict(Counter), set()
        predictions = model.predict(str(root / "valid.txt"), stream=True, device=device, batch=batch,
                                    imgsz=640, conf=.25, iou=.5, max_det=1000, augment=False,
                                    verbose=False, save=False)
        for result in predictions:
            ident = Path(result.path).stem
            if ident not in references or ident in seen:
                raise ValueError("Unexpected validation prediction")
            seen.add(ident)
            boxes = [{"target": classes[int(c)], "box": b} for c, b in
                     zip(result.boxes.cls.tolist(), result.boxes.xyxyn.tolist())]
            annotations = [a for a in references[ident] if a["target"] in classes]
            outcomes = reference_outcomes(annotations, boxes)
            predicted = {p["target"] for p in boxes}
            photo_keys = set()
            for annotation, outcome in zip(annotations, outcomes):
                cls, source = annotation["target"], annotation["source"]
                for key in ((source, cls), ("ALL", cls)):
                    c = counts[key]
                    c["references"] += 1
                    c["strict"] += int(outcome["strict"])
                    c["center"] += int(outcome["center"])
                    c["other_class"] += int(bool(outcome["other_class"]))
                    photo_keys.add(key)
            for key in photo_keys:
                counts[key]["positive_photos"] += 1
                counts[key]["class_predicted_photos"] += int(key[1] in predicted)
        if seen != set(references):
            raise ValueError("Incomplete validation predictions")
        rows.extend({"pilot": name, "source": source, "class": cls, **values}
                    for (source, cls), values in sorted(counts.items()))
        settings[name] = fingerprint
    write_csv(output / "source_metrics.csv", rows)
    (output / "settings.json").write_text(json.dumps({"manifest_sha256": manifest_sha,
        "checkpoints": settings, "images": len(references), "confidence": .25, "nms_iou": .5,
        "match_iou": .5, "imgsz": 640, "notes": "Merged reference targets attributed to their recorded "
        "source. Unknown findings remain unverified. Center matches may include oversized boxes."
    }, indent=2) + "\n", encoding="utf8")
    return rows


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def plot_overview(results, output):
    """Plot the largest validation source per class against the remaining sources."""
    from plot_dental_box_consistency import (
        GRID,
        INK,
        MUTED,
        canvas,
        font,
        heading,
        label,
    )

    image, draw = canvas(1220, 710)
    heading(draw, "Source agreement by class", "Validation | strict matches adjusted for shared box-size bands")
    source_color, other_color = "#087f8c", "#b96a13"
    for x, color, text in ((28, source_color, "Largest source"), (180, other_color, "Other sources")):
        draw.rectangle((x, 84, x + 13, 97), fill=color)
        draw.text((x + 19, 80), text, font=font(14), fill=INK)
    draw.text((970, 80), "Shared-band boxes", font=font(14, True), fill=INK)
    left, width, top, step = 445, 400, 128, 75
    for tick in range(6):
        x = left + width * tick / 5
        draw.line((x, 112, x, 644), fill=GRID)
        draw.text((x, 96), f"{tick * 20}%", font=font(12), fill=MUTED, anchor="mt")
    comparisons = {(r["class"], r["source"]): r for r in results["comparisons"]}
    for i, cls in enumerate(CLASSES):
        y = top + i * step
        sources = [r for r in results["sources"] if r["class"] == cls and r["valid_boxes"]]
        biggest = max(sources, key=lambda r: (r["valid_boxes"], r["source"]))
        source = biggest["source"]
        draw.text((28, y + 5), label(cls), font=font(17, True), fill=INK)
        draw.text((28, y + 29), source, font=font(14), fill=MUTED)
        comp = comparisons.get((cls, source))
        if not comp or comp["adjusted_source_strict"] is None:
            message = "No other source" if not comp else "No shared bands with enough boxes"
            draw.text((left + 8, y + 14), message, font=font(14), fill=MUTED)
            continue
        for j, (name, color) in enumerate((("source", source_color), ("other", other_color))):
            value = comp["adjusted_" + name + "_strict"]
            cy = y + j * 22
            draw.rectangle((left, cy, left + width * value, cy + 14), fill=color)
            draw.text((left + width * value + 6, cy - 3), f"{value:.1%}", font=font(13, True), fill=INK)
        draw.text((970, y + 4), f'{comp["source_in_shared_bands"]} / {comp["other_in_shared_bands"]}',
                  font=font(15), fill=INK)
    draw.text((28, 669), "Shared bands require at least 5 boxes on each side. Size adjustment does not establish cause.",
              font=font(14), fill=MUTED)
    image.save(output / "source_agreement.png")


def report(train, valid):
    by_class, edges = assign_bands(valid)
    train_groups, valid_groups = defaultdict(list), defaultdict(list)
    for row in train:
        train_groups[row["class"], row["source"]].append(row)
    for row in valid:
        valid_groups[row["class"], row["source"]].append(row)
    class_rows, source_rows, comparisons, bands, cross, mappings, cross_comparisons = [], [], [], [], [], [], []
    for cls in CLASSES:
        t = [r for r in train if r["class"] == cls]
        v = by_class.get(cls, [])
        class_rows.append({"class": cls, **summarize_group(t, v)})
        for _, source in sorted(k for k in train_groups.keys() | valid_groups.keys() if k[0] == cls):
            st, sv = train_groups[cls, source], valid_groups[cls, source]
            source_rows.append({"class": cls, "source": source, **summarize_group(st, sv)})
            comp = source_comparison(v, source)
            if comp:
                comparisons.append({"class": cls, "source": source, **comp})
            for band in range(4):
                items = [r for r in sv if r["band"] == band]
                if items:
                    bands.append({"class": cls, "source": source, "band": band + 1,
                                  "boxes": len(items), "strict": sum(r["strict"] for r in items),
                                  "center": sum(r["center"] for r in items)})
            for target, n in Counter(r["other_class"] for r in sv if r["other_class"]).most_common():
                cross.append({"reference": cls, "source": source, "prediction": target, "boxes": n})
                comp = source_comparison(v, source, overlap_target=target)
                if comp:
                    cross_comparisons.append({"reference": cls, "source": source, "prediction": target, **comp})
            for split, items in (("train", st), ("valid", sv)):
                for (label, mapping), n in Counter((r["label"], r["mapping"]) for r in items).most_common():
                    mappings.append({"class": cls, "source": source, "split": split,
                                     "label": label, "mapping": mapping, "boxes": n})
    return {"classes": class_rows, "sources": source_rows, "comparisons": comparisons,
            "size_bands": bands, "cross_class": cross, "cross_comparisons": cross_comparisons,
            "mappings": mappings, "annotation_overlaps": [
                {"split": split, **row} for split, items in (("train", train), ("valid", valid))
                for row in label_overlaps(items)], "area_quartiles": edges}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path, nargs="?")
    parser.add_argument("--checkpoint", type=Path, default=Path("ml/checkpoints/toothpic_detector/best.pt"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--paired-geometry", action="store_true",
                        help="Compare source and merged geometry on identical validation targets")
    parser.add_argument("--pilot", action="append", default=[], metavar="NAME=RUN",
                        help="Compare local pilot checkpoints by source on frozen validation")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.pilot:
        pilots = {}
        for item in args.pilot:
            name, separator, path = item.partition("=")
            if not separator or not name or not path or name in pilots:
                parser.error("Each --pilot must be a unique NAME=RUN")
            pilots[name] = Path(path)
        rows = compare_pilot_sources(pilots, OFFICIAL_ROOT, args.output, args.device)
        print(f"Wrote {len(rows)} pilot/source/class comparisons")
        return
    if args.review is None:
        parser.error("A review path is required unless --pilot is used")
    if args.paired_geometry:
        rows = run_paired_geometry(args.review, OFFICIAL_ROOT, args.checkpoint, args.output)
        print(f"Wrote {len(rows)} source/class comparisons")
        return
    train, valid, settings = read_inputs(args.review, OFFICIAL_ROOT, args.checkpoint)
    results = report(train, valid)
    args.output.mkdir(parents=True)
    for name, rows in results.items():
        if name != "area_quartiles":
            write_csv(args.output / (name + ".csv"), rows)
    plot_overview(results, args.output)
    (args.output / "settings.json").write_text(json.dumps({"inputs": settings,
        "area_quartiles": results["area_quartiles"], "minimum_boxes_per_group_per_band": 5,
        "comparison_weights": "minimum source and other reference count in each shared band"}, indent=2) + "\n",
        encoding="utf8")
    print(f"Wrote source audit for {len(train)} training and {len(valid)} validation boxes")


if __name__ == "__main__":
    main()
