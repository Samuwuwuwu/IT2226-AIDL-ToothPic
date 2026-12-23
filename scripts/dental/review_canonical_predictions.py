"""Build local validation contact sheets for the selected dental detector."""

import argparse
import hashlib
import html
import json
from collections import defaultdict
from pathlib import Path

from aidl_ml.detection import CLASSES
from aidl_ml.detection.checkpoint_provenance import verify_checkpoint
from aidl_ml.detection.data import sha
from aidl_ml.detection.dataset_export import OFFICIAL_ROOT, validate_export
from aidl_ml.detection.diagnostics import font, match_boxes
from aidl_ml.detection.review import iou
from PIL import Image, ImageDraw, ImageOps

COHORTS = ("matched", "missed_class", "localization", "cross_class", "unlabelled_prediction")
CONFIDENCE = 0.25


def rank(seed, *parts):
    return hashlib.sha256(":".join(map(str, (seed, *parts))).encode()).digest()


def candidates(ident, annotations, predictions, sources):
    """Describe reference matches without treating missing labels as negatives."""
    matches, _, unmatched = match_boxes(annotations, predictions, .5)
    result = []

    def add(cohort, target, ai=None, pi=None, overlap=None):
        source = annotations[ai]["source"] if ai is not None else "+".join(sources)
        result.append({"id": ident, "cohort": cohort, "class": target, "annotation": ai,
                       "prediction": pi, "source": source, "iou": overlap})

    for ai, pi, overlap in matches:
        add("matched", annotations[ai]["target"], ai, pi, overlap)
    for ai in unmatched:
        a = annotations[ai]
        same = [(iou(a["box"], p["box"]), pi) for pi, p in enumerate(predictions)
                if p["target"] == a["target"]]
        if same:
            overlap, pi = max(same)
            add("localization", a["target"], ai, pi, overlap)
        else:
            add("missed_class", a["target"], ai)
        other = [(iou(a["box"], p["box"]), pi) for pi, p in enumerate(predictions)
                 if p["target"] != a["target"]]
        overlap, pi = max(other, default=(0, None))
        if overlap >= .5:
            add("cross_class", a["target"], ai, pi, overlap)
    known = {a["target"] for a in annotations}
    for pi, p in enumerate(predictions):
        if p["target"] not in known:
            add("unlabelled_prediction", p["target"], pi=pi)
    return result


def select_group(items, limit, seed, used):
    ordered = sorted(items, key=lambda x: rank(seed, x["cohort"], x["class"], x["id"],
                                                x["annotation"], x["prediction"]))
    chosen, images, sources = [], set(), set()
    # Prefer fresh photos and different sources before filling the group.
    for fresh, diverse in ((True, True), (True, False), (False, True), (False, False)):
        for item in ordered:
            if len(chosen) >= limit:
                return chosen
            ident, source = item["id"], item["source"]
            if ident in images or (fresh and ident in used) or (diverse and source in sources):
                continue
            chosen.append(item)
            images.add(ident)
            sources.add(source)
    return chosen


def random_focus(annotations, predictions):
    """Highlight the highest-score prediction and its closest same-class reference."""
    if not predictions:
        return (0 if annotations else None), None, None
    pi = max(range(len(predictions)), key=lambda i: predictions[i]["score"])
    same = [(iou(a["box"], predictions[pi]["box"]), ai) for ai, a in enumerate(annotations)
            if a["target"] == predictions[pi]["target"]]
    if not same:
        return None, pi, None
    overlap, ai = max(same)
    return ai, pi, overlap


def card(path, annotations, predictions, item):
    with Image.open(path) as image:
        image = ImageOps.contain(image.convert("RGB"), (540, 284))
    panel = Image.new("RGB", (560, 365), "#182332")
    x0, y0 = (560 - image.width) // 2, (288 - image.height) // 2
    panel.paste(image, (x0, y0))
    draw = ImageDraw.Draw(panel)

    def box(coords, color, width):
        xy = (x0 + coords[0] * image.width, y0 + coords[1] * image.height,
              x0 + coords[2] * image.width, y0 + coords[3] * image.height)
        draw.rectangle(xy, outline=color, width=width)

    for a in annotations:
        box(a["box"], "#48c984", 1)
    for p in predictions:
        box(p["box"], "#ffad42", 1)
    ai, pi, selected_iou = item.get("annotation"), item.get("prediction"), item.get("iou")
    if item["cohort"] == "random":
        ai, pi, selected_iou = random_focus(annotations, predictions)
    if ai is not None:
        box(annotations[ai]["box"], "#43ff8b", 4)
    if pi is not None:
        box(predictions[pi]["box"], "#ff9d19", 4)
    target = item.get("class", "random")
    draw.text((9, 291), f'{item["cohort"]} | {target}', font=font(18), fill="white")
    ref = annotations[ai]["target"] if ai is not None else "-"
    pred = (f'{predictions[pi]["target"]} {predictions[pi]["score"]:.2f}' if pi is not None else "-")
    overlap = f" | IoU {selected_iou:.2f}" if selected_iou is not None else ""
    draw.text((9, 316), f"ref {ref} | pred {pred}{overlap}"[:66], font=font(14), fill="#d6e2f2")
    draw.text((9, 338), f'{item["source"]} | {item["id"][4:16]}'[:66], font=font(13), fill="#aebfd6")
    return panel


def sheet(items, records, paths, output, title):
    canvas = Image.new("RGB", (1120, 42 + ((len(items) + 1) // 2) * 365), "#101827")
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 8), title + " | green reference, orange prediction", font=font(20), fill="white")
    for index, item in enumerate(items):
        record = records[item["id"]]
        image = card(paths[item["id"]], record["annotations"], record["predictions"], item)
        canvas.paste(image, ((index % 2) * 560, 42 + (index // 2) * 365))
    canvas.save(output, quality=91)


def run(checkpoint, output, device, batch, per_group, random_count, seed):
    from ultralytics import YOLO

    if per_group < 1 or random_count < 0 or batch < 1:
        raise ValueError("Invalid sample size")
    if output.exists():
        raise FileExistsError(output)
    provenance = verify_checkpoint(checkpoint)
    validate_export(OFFICIAL_ROOT, verify_images=False)
    export = json.loads((OFFICIAL_ROOT / "export.json").read_text(encoding="utf8"))
    rows = json.loads((OFFICIAL_ROOT / "provenance.json").read_text(encoding="utf8"))
    paths = {ident: Path(row["image_path"]) for ident, row in rows.items() if row["split"] == "valid"}
    model = YOLO(str(checkpoint))
    if list(model.names.values()) != list(CLASSES):
        raise ValueError("Unexpected checkpoint classes")
    output.mkdir(parents=True)
    records, groups = {}, defaultdict(list)
    with (output / "predictions.jsonl").open("w", encoding="utf8") as stream:
        images = list(paths.values())
        for start in range(0, len(images), batch):
            # Ultralytics treats a list of paths as one batch, regardless of
            # its batch argument. Bound the list here to keep GPU memory small.
            results = model.predict([str(p) for p in images[start:start + batch]], device=device, batch=batch,
                                    imgsz=640, conf=CONFIDENCE, iou=.5, max_det=1000,
                                    agnostic_nms=False, augment=False, verbose=False, save=False)
            for result in results:
                ident = Path(result.path).stem
                if ident not in paths or ident in records:
                    raise ValueError("Unexpected or duplicate validation prediction")
                row = rows[ident]
                predictions = [{"target": CLASSES[int(c)], "box": b, "score": float(s)}
                               for c, b, s in zip(result.boxes.cls.tolist(), result.boxes.xyxyn.tolist(),
                                                  result.boxes.conf.tolist())]
                annotations = row["source_annotations"]
                records[ident] = {"annotations": annotations, "predictions": predictions}
                stream.write(json.dumps({"image_id": ident, "boxes": predictions}) + "\n")
                for item in candidates(ident, annotations, predictions, row["sources"]):
                    groups[item["class"], item["cohort"]].append(item)
    if set(records) != set(paths):
        raise ValueError("Incomplete validation predictions")

    selected, sheets, used = [], [], set()
    for target in CLASSES:
        for cohort in COHORTS:
            items = select_group(groups[target, cohort], per_group, seed, used)
            used.update(item["id"] for item in items)
            selected.extend(items)
            for start in range(0, len(items), 6):
                filename = f"{target}_{cohort}_{start // 6 + 1:02d}.jpg"
                sheet(items[start:start + 6], records, paths, output / filename, f"{target} | {cohort}")
                sheets.append(filename)
    random_ids = sorted(paths, key=lambda ident: rank(seed, "random", ident))[:random_count]
    random_items = [{"id": ident, "cohort": "random", "source": "+".join(rows[ident]["sources"])}
                    for ident in random_ids]
    selected.extend(random_items)
    for start in range(0, len(random_items), 6):
        filename = f"random_{start // 6 + 1:02d}.jpg"
        sheet(random_items[start:start + 6], records, paths, output / filename, "Random validation photos")
        sheets.append(filename)
    summary = {"split": "val", "validation_photos": len(records), "checkpoint_sha256": provenance["checkpoint_sha256"],
               "manifest_sha256": export["files_sha256"]["manifest.jsonl"], "confidence": CONFIDENCE,
               "nms_iou": .5, "match_iou": .5, "imgsz": 640, "seed": seed, "per_group": per_group,
               "sample_cards": len(selected), "unique_sample_photos": len({x["id"] for x in selected}),
               "candidate_counts": {f"{c}/{g}": len(groups[c, g]) for c in CLASSES for g in COHORTS},
               "sheets": sheets, "predictions_sha256": sha(output / "predictions.jsonl")}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    (output / "sample.json").write_text(json.dumps(selected, indent=2), encoding="utf8")
    figures = "".join(f'<figure><a href="{f}"><img loading="lazy" src="{f}"></a>'
                      f'<figcaption>{html.escape(f)}</figcaption></figure>' for f in sheets)
    (output / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>Validation review</title>'
        '<style>body{font:15px system-ui;background:#101827;color:white}main{display:grid;'
        'grid-template-columns:repeat(auto-fit,minmax(450px,1fr))}img{width:100%}figure{margin:8px}</style>'
        '<h1>Validation contact sheets</h1><p>Green: reference. Orange: prediction. Thick outlines mark '
        'the selected pair. Unlabelled predictions have unknown correctness.</p>'
        f'<main>{figures}</main>', encoding="utf8")
    return summary


def review_local_pair(run_dirs, output, device, seed=42):
    """Render the same stratified validation photos for both local-box pilots."""
    from aidl_ml.detection.label_harmonization import LOCAL_CLASSES
    from ultralytics import YOLO

    if output.exists():
        raise FileExistsError(output)
    validate_export(OFFICIAL_ROOT, verify_images=False)
    manifest_sha = sha(OFFICIAL_ROOT / "manifest.jsonl")
    provenance = json.loads((OFFICIAL_ROOT / "provenance.json").read_text(encoding="utf8"))
    records, paths = {}, {}
    with (OFFICIAL_ROOT / "manifest.jsonl").open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            if row.get("status") != "accepted" or row.get("split") != "valid":
                continue
            ident = row["image_id"]
            records[ident] = {"annotations": [a for a in row["annotations"] if a["target"] in LOCAL_CLASSES],
                              "group": row["split_group_id"], "source": row["primary_source"]}
            paths[ident] = Path(provenance[ident]["image_path"])
    selected, families = [], set()
    for cls in (*LOCAL_CLASSES, "no_local_label"):
        candidates = [ident for ident, row in records.items()
                      if (any(a["target"] == cls for a in row["annotations"]) if cls != "no_local_label"
                          else not row["annotations"])]
        for ident in sorted(candidates, key=lambda i: rank(seed, cls, i)):
            if records[ident]["group"] in families:
                continue
            selected.append({"id": ident, "cohort": "random", "class": cls,
                             "source": records[ident]["source"]})
            families.add(records[ident]["group"])
            if sum(item["class"] == cls for item in selected) == 6:
                break
    output.mkdir(parents=True)
    (output / "selection.json").write_text(json.dumps({"seed": seed, "manifest_sha256": manifest_sha,
        "items": selected}, indent=2) + "\n", encoding="utf8")
    for run_dir in run_dirs:
        report = json.loads((run_dir / "localization_metrics.json").read_text(encoding="utf8"))
        checkpoint = run_dir / "weights" / "best.pt"
        if (report["manifest_sha256"] != manifest_sha or sha(checkpoint) != report["checkpoint_sha256"]
                or report["classes"] != list(LOCAL_CLASSES)):
            raise ValueError("Local pilot checkpoint or validation manifest differs")
        model = YOLO(str(checkpoint))
        if list(model.names.values()) != list(LOCAL_CLASSES):
            raise ValueError("Unexpected local pilot classes")
        dest = output / report["mode"]
        dest.mkdir()
        predictions = {}
        for start in range(0, len(selected), 8):
            batch = selected[start:start + 8]
            results = model.predict([str(paths[item["id"]]) for item in batch], device=device, imgsz=640,
                                    conf=CONFIDENCE, iou=.5, augment=False, verbose=False, save=False)
            for item, result in zip(batch, results, strict=True):
                predictions[item["id"]] = {"annotations": records[item["id"]]["annotations"],
                    "predictions": [{"target": LOCAL_CLASSES[int(c)], "box": b, "score": float(s)}
                                    for c, b, s in zip(result.boxes.cls.tolist(), result.boxes.xyxyn.tolist(),
                                                       result.boxes.conf.tolist(), strict=True)]}
        for start in range(0, len(selected), 6):
            sheet(selected[start:start + 6], predictions, paths, dest / f"sheet_{start // 6 + 1:02d}.jpg",
                  f"{report['mode']} | local-box pilot")
        (dest / "predictions.jsonl").write_text("".join(json.dumps({"id": i, "boxes": r["predictions"]}) + "\n"
                                                       for i, r in predictions.items()), encoding="utf8")
    return len(selected)


def evaluate_local_test(run_dirs, output, device):
    """Evaluate the preselected local pilots on the unchanged frozen test boxes."""
    import tempfile
    from unittest.mock import patch

    import yaml
    from aidl_ml.detection.label_harmonization import LOCAL_CLASSES
    from experiment_dental_localization import local_line, local_metrics
    from ultralytics import YOLO
    from ultralytics.data import dataset as dataset_module

    if output.exists():
        raise FileExistsError(output)
    validate_export(OFFICIAL_ROOT, verify_images=False)
    manifest_sha = sha(OFFICIAL_ROOT / "manifest.jsonl")
    provenance = json.loads((OFFICIAL_ROOT / "provenance.json").read_text(encoding="utf8"))
    records = []
    with (OFFICIAL_ROOT / "manifest.jsonl").open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            if row.get("status") == "accepted" and row.get("split") == "test":
                records.append(row)
    records.sort(key=lambda r: r["image_id"])
    if not records:
        raise ValueError("Empty test population")
    test_ids = "\n".join(r["image_id"] for r in records)
    reports = {}
    with tempfile.TemporaryDirectory(prefix="dental_local_test_") as tmp:
        tmp = Path(tmp)
        labels, paths = {}, []
        for row in records:
            ident = row["image_id"]
            path = Path(provenance[ident]["image_path"]).resolve()
            label = tmp / (ident + ".txt")
            boxes = [a for a in row["annotations"] if a["target"] in LOCAL_CLASSES]
            label.write_text("\n".join(map(local_line, boxes)) + ("\n" if boxes else ""), encoding="utf8")
            labels[path] = str(label)
            paths.append(path.as_posix())
        (tmp / "test.txt").write_text("\n".join(paths) + "\n", encoding="utf8")
        config = {"path": tmp.as_posix(), "train": (OFFICIAL_ROOT / "train.txt").as_posix(),
                  "val": "test.txt", "test": "test.txt", "names": list(LOCAL_CLASSES)}
        dataset = tmp / "dataset.yaml"
        dataset.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf8")

        def label_paths(images):
            return [labels[Path(p).resolve()] for p in images]

        for run_dir in run_dirs:
            report = json.loads((run_dir / "localization_metrics.json").read_text(encoding="utf8"))
            checkpoint = run_dir / "weights" / "best.pt"
            if (report["manifest_sha256"] != manifest_sha or sha(checkpoint) != report["checkpoint_sha256"]
                    or report["classes"] != list(LOCAL_CLASSES) or report["mode"] in reports):
                raise ValueError("Local pilot checkpoint or test contract differs")
            model = YOLO(str(checkpoint))
            if list(model.names.values()) != list(LOCAL_CLASSES):
                raise ValueError("Unexpected local pilot classes")
            with patch.object(dataset_module, "img2label_paths", side_effect=label_paths):
                metrics = model.val(data=str(dataset), split="test", device=device, imgsz=640, batch=16,
                                    workers=0, augment=False, plots=False, project=str(tmp),
                                    name=report["mode"], exist_ok=True, verbose=False)
            reports[report["mode"]] = {"checkpoint_sha256": report["checkpoint_sha256"],
                                       "metrics": local_metrics(metrics)}
    result = {"split": "test", "images": len(records), "manifest_sha256": manifest_sha,
              "test_ids_sha256": hashlib.sha256(test_ids.encode()).hexdigest(), "runs": reports,
              "notes": "Preselected checkpoints. Original local-class reference boxes, all frozen test photos. "
                       "No test-time augmentation or model selection."}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("ml/checkpoints/toothpic_detector/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("ml/runs/detection/canonical_visual_review"))
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--per-group", type=int, default=6)
    parser.add_argument("--random", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local-pair", type=Path, nargs=2, metavar=("MIXED_RUN", "GOLD_RUN"))
    parser.add_argument("--local-test", type=Path, nargs=2, metavar=("MIXED_RUN", "GOLD_RUN"))
    args = parser.parse_args()
    if args.local_test:
        result = evaluate_local_test(args.local_test, args.output, args.device)
        print(json.dumps({k: v["metrics"]["map50_95"] for k, v in result["runs"].items()}))
        return
    if args.local_pair:
        print(f"Reviewed {review_local_pair(args.local_pair, args.output, args.device, args.seed)} validation photos")
        return
    result = run(args.checkpoint, args.output, args.device, args.batch, args.per_group, args.random, args.seed)
    print(json.dumps({k: result[k] for k in ("validation_photos", "sample_cards", "unique_sample_photos")}, indent=2))


if __name__ == "__main__":
    main()
