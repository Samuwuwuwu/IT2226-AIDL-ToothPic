"""Small source-held YOLO pilots and prediction banks on the frozen training view."""

import argparse
import hashlib
import json
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml
from ultralytics import YOLO
from ultralytics.data import dataset as dataset_module

from aidl_ml.detection import CLASSES
from aidl_ml.detection.data import sha, yolo_line
from aidl_ml.detection.dataset_export import OFFICIAL_ROOT
from aidl_ml.detection.diagnostics import match_boxes
from aidl_ml.detection.label_harmonization import (
    LOCAL_CLASSES,
    same_target_evidence,
    supervision_role,
)
from aidl_ml.detection.review import iou

INITIAL = Path("ml/checkpoints/yolo11/yolo11s.pt")
INITIAL_SHA = "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"
DEFAULT_SOURCES = ("ods", "oral_diseases_2", "dental_dataset", "gingivitisseg", "autooral")


def rank(ident):
    return hashlib.sha256(("42:" + ident).encode()).digest()


def boxes_unique(items):
    found = {}
    for a in items:
        found.setdefault((a["target"], tuple(a["box"])), a)
    return list(found.values())


def load_rows(root):
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf8"))
    rows = []
    with (root / "manifest.jsonl").open(encoding="utf8") as f:
        for r in map(json.loads, f):
            if r.get("status") != "accepted" or r["split"] not in ("train", "valid"):
                continue
            p = provenance[r["image_id"]]
            refs = defaultdict(list)
            for a in r["annotations"]:
                for e in same_target_evidence(a):
                    refs[e["source"]].append({k: e.get(k) for k in
                        ("target", "box", "source", "original_label", "annotation_ref", "kind", "mapping")})
            rows.append({"id": r["image_id"], "group": r["split_group_id"], "split": r["split"],
                         "source": r["primary_source"], "sources": p["sources"], "path": p["image_path"],
                         "boxes": boxes_unique(r["annotations"]),
                         "references": {s: boxes_unique(v) for s, v in refs.items()}})
    return rows


def select(rows, limit):
    """Round-robin sources, selecting at most one image per family."""
    groups, buckets = set(), defaultdict(list)
    for r in sorted(rows, key=lambda r: rank(r["id"])):
        if r["boxes"]:
            buckets[r["source"]].append(r)
    queues = [buckets[s] for s in sorted(buckets)]
    chosen = []
    for step in range(max(map(len, queues), default=0)):
        for q in queues:
            if step < len(q) and q[step]["group"] not in groups:
                chosen.append(q[step])
                groups.add(q[step]["group"])
                if len(chosen) == limit:
                    return chosen
    return chosen


def source_family_groups(rows, source):
    """Exclude families carrying this source's raster or merged box evidence."""
    return {r["group"] for r in rows if source in r["sources"] or source in r["references"]}


def write_view(root, train, valid):
    root.mkdir(parents=True)
    labels = {}
    for split, items in (("train", train), ("valid", valid)):
        folder = root / split / "labels"
        folder.mkdir(parents=True)
        paths = []
        for r in items:
            path = Path(r["path"]).resolve()
            label = folder / (r["id"] + ".txt")
            label.write_text("\n".join(yolo_line(a["target"], a["box"]) for a in r["boxes"]) + "\n", encoding="utf8")
            labels[path] = str(label)
            paths.append(path.as_posix())
        (root / (split + ".txt")).write_text("\n".join(paths) + "\n", encoding="utf8")
    data = root / "dataset.yaml"
    data.write_text(yaml.safe_dump({"path": root.as_posix(), "train": "train.txt",
                                   "val": "valid.txt", "names": list(CLASSES)}, sort_keys=False), encoding="utf8")
    return data, labels


def match_scored_boxes(refs, preds, threshold=.5):
    """Match highest-confidence predictions first, as in the AP calculation."""
    matches, unmatched, used = [], [], set()
    for pi in sorted(range(len(preds)), key=lambda i: -preds[i]["score"]):
        p = preds[pi]
        options = [(iou(a["box"], p["box"]), i) for i, a in enumerate(refs)
                   if i not in used and a["target"] == p["target"]]
        overlap, ai = max(options, default=(0, -1))
        if overlap >= threshold:
            used.add(ai)
            matches.append((ai, pi, overlap))
        else:
            unmatched.append(pi)
    return matches, unmatched, [i for i in range(len(refs)) if i not in used]


def score_boxes(records):
    """Confidence-ordered, one-to-one same-class matching at IoU 0.5."""
    scores = defaultdict(list)
    counts = Counter()
    for row in records:
        refs, preds = row["references"], row["predictions"]
        for a in refs:
            counts[a["target"]] += 1
        matches, _, _ = match_scored_boxes(refs, preds)
        hits = {pi for _, pi, _ in matches}
        for pi in sorted(range(len(preds)), key=lambda i: -preds[i]["score"]):
            p = preds[pi]
            scores[p["target"]].append((p["score"], pi in hits))
    result = {}
    for c in CLASSES:
        if counts[c]:
            # average_precision needs the full number of references, including missed boxes.
            pairs = sorted(scores[c], reverse=True)
            tp, ap = 0, 0.
            for i, (_, hit) in enumerate(pairs, 1):
                tp += hit
                if hit:
                    ap += tp / i / counts[c]
            result[c] = {"reference_boxes": counts[c], "predictions": len(pairs), "ap50": ap,
                         "recall50_at_0.25": sum(hit and s >= .25 for s, hit in pairs)/counts[c]}
    return result


def scored_record(row):
    """Exclude unresolved combined-label evidence from strict box scoring."""
    refs = [a for a in row["references"] if supervision_role(a) != "ambiguous"]
    ambiguous = {a["target"] for a in row["references"] if supervision_role(a) == "ambiguous"}
    masked = ambiguous - {a["target"] for a in refs}
    return {**row, "references": refs, "predictions": [p for p in row["predictions"] if p["target"] not in masked],
            "masked_classes": sorted(set(row.get("masked_classes", [])) | masked)}


def predict(model, challenge, source, output, device):
    records = []
    with output.open("w", encoding="utf8") as f:
        for start in range(0, len(challenge), 8):
            batch = challenge[start:start+8]
            results = model.predict([r["path"] for r in batch], device=device, imgsz=640, conf=.01,
                                    iou=.5, max_det=300, verbose=False, save=False)
            for r, out in zip(batch, results, strict=True):
                refs = r["references"].get(source, [])
                # A positive from a different source is not a certified negative for this source.
                other = {a["target"] for a in r["boxes"]} - {a["target"] for a in refs}
                pred = [{"target": CLASSES[int(c)], "box": b, "score": float(s)}
                        for c, b, s in zip(out.boxes.cls.tolist(), out.boxes.xyxyn.tolist(),
                                           out.boxes.conf.tolist(), strict=True)
                        if CLASSES[int(c)] not in other]
                record = {"id": r["id"], "group": r["group"], "source": source, "path": r["path"],
                          "references": refs, "predictions": pred, "masked_classes": sorted(other)}
                records.append(scored_record(record))
                f.write(json.dumps(record) + "\n")
    return score_boxes(records)


def replace_matched(boxes, predictions):
    """Replace only matched local boxes. Preserve every other instance."""
    indices = [i for i, a in enumerate(boxes) if a["target"] in LOCAL_CLASSES and supervision_role(a) == "local"]
    local = [boxes[i] for i in indices]
    matches, _, _ = match_boxes(local, predictions, threshold=.2)
    revised, changes = list(boxes), []
    for ai, pi, overlap in matches:
        index, proposal = indices[ai], predictions[pi]
        original = boxes[index]
        revised[index] = {**original, "box": proposal["box"]}
        changes.append({"class": original["target"], "source": original.get("source"), "original": original["box"],
                        "proposal": proposal["box"], "score": proposal["score"], "iou": overlap})
    return revised, changes


def teacher_view(train, checkpoint, device, output):
    """Generate proposals on training photos using the matching source-held pilot."""
    model = YOLO(str(checkpoint))
    if list(model.names.values()) != list(CLASSES):
        raise ValueError("Unexpected teacher classes")
    revised, counts = [], Counter()
    with output.open("w", encoding="utf8") as f:
        for start in range(0, len(train), 8):
            batch = train[start:start+8]
            results = model.predict([r["path"] for r in batch], device=device, imgsz=640, conf=.35,
                                    iou=.5, max_det=1000, verbose=False, save=False)
            for row, result in zip(batch, results, strict=True):
                pred = [{"target": CLASSES[int(c)], "box": b, "score": float(s)} for c, b, s in
                        zip(result.boxes.cls.tolist(), result.boxes.xyxyn.tolist(), result.boxes.conf.tolist(), strict=True)
                        if CLASSES[int(c)] in LOCAL_CLASSES]
                boxes, changes = replace_matched(row["boxes"], pred)
                for change in changes:
                    counts[change["class"]] += 1
                    f.write(json.dumps({"image_id": row["id"], **change}) + "\n")
                revised.append({**row, "boxes": boxes})
    return revised, counts


def run(output, sources, device, epochs, limit, batch, teacher_root=None):
    if output.exists():
        raise FileExistsError(output)
    if sha(INITIAL) != INITIAL_SHA:
        raise ValueError("Unexpected initial checkpoint")
    rows = load_rows(OFFICIAL_ROOT)
    output.mkdir(parents=True)
    report = {"manifest_sha256": sha(OFFICIAL_ROOT / "manifest.jsonl"), "initial_sha256": INITIAL_SHA,
              "seed": 42, "epochs": epochs, "limit": limit, "batch": batch, "sources": {}}
    teacher_report = None
    if teacher_root:
        teacher_report = json.loads((teacher_root / "report.json").read_text(encoding="utf8"))
        if teacher_report["manifest_sha256"] != report["manifest_sha256"] or teacher_report["limit"] != limit:
            raise ValueError("Teacher and student training views differ")
        report["teacher_policy"] = "Matched local boxes only, confidence >= 0.35 and IoU >= 0.2."
    for source in sources:
        held = source_family_groups(rows, source)
        train = select([r for r in rows if r["split"] == "train" and r["group"] not in held], limit)
        valid = select([r for r in rows if r["split"] == "valid" and r["group"] not in held], 400)
        challenge = [r for r in rows if source in r["sources"]]
        assert not {r["group"] for r in train + valid} & held
        dest = output / source
        dest.mkdir()
        teacher_counts = None
        if teacher_report:
            checkpoint = teacher_root / source / "best.pt"
            if (sha(checkpoint) != teacher_report["sources"][source]["checkpoint_sha256"] or
                    len(train) != teacher_report["sources"][source]["train_images"]):
                raise ValueError("Teacher checkpoint or training population differs")
            train, teacher_counts = teacher_view(train, checkpoint, device, dest / "proposals.jsonl")
        print(f"Detector {source} train={len(train)} valid={len(valid)} held={len(challenge)}", flush=True)
        with tempfile.TemporaryDirectory(prefix="toothpic_failure_") as tmp:
            temp = Path(tmp).resolve()
            data, labels = write_view(temp / "view", train, valid)

            def label_paths(paths, labels=labels):
                return [labels[Path(p).resolve()] for p in paths]

            with patch.object(dataset_module, "img2label_paths", side_effect=label_paths):
                model = YOLO(str(INITIAL))
                model.train(data=str(data), epochs=epochs, batch=batch, imgsz=640, device=device, seed=42,
                            patience=epochs, workers=0, cache="ram", optimizer="AdamW", lr0=.0005, lrf=.2,
                            warmup_epochs=1, deterministic=True, mosaic=0, mixup=0, copy_paste=0, close_mosaic=0,
                            hsv_h=0, hsv_s=0, hsv_v=0, degrees=0, translate=.1, scale=.5, shear=0,
                            perspective=0, flipud=0, fliplr=.5, plots=False, project=str(temp), name="pilot")
            checkpoint = dest / "best.pt"
            shutil.copy2(model.trainer.best, checkpoint)
        scores = predict(YOLO(str(checkpoint)), challenge, source, dest / "predictions.jsonl", device)
        report["sources"][source] = {"train_images": len(train), "train_primary_sources": dict(Counter(r["source"] for r in train)),
                                     "valid_images": len(valid), "held_images": len(challenge),
                                     "checkpoint_sha256": sha(checkpoint), "scores": scores}
        if teacher_counts is not None:
            report["sources"][source]["teacher_replacements"] = dict(teacher_counts)
            report["sources"][source]["teacher_sha256"] = teacher_report["sources"][source]["checkpoint_sha256"]
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")


def fusion(detector, matrix, cache, output):
    """Rerank existing boxes with image scores. Geometry and candidates stay fixed."""
    if output.exists():
        raise FileExistsError(output)
    d = json.loads((detector / "report.json").read_text(encoding="utf8"))
    m = json.loads((matrix / "matrix.json").read_text(encoding="utf8"))
    recipes = [r for r in ("baseline", "combined_healthy") if r in m["recipes"]]
    result = {"manifest_sha256": d["manifest_sha256"], "seeds": m["seeds"], "sources": {}}
    if d["manifest_sha256"] != m["manifest_sha256"]:
        raise ValueError("Detector and classifier manifests differ")
    meta = json.loads((cache / "rows.json").read_text(encoding="utf8"))
    id_to_index = {r["id"]: i for i, r in enumerate(meta["rows"])}

    def ap(pairs, n):
        tp, total = 0, 0.
        for i, (_, hit) in enumerate(sorted(pairs, reverse=True), 1):
            tp += hit
            if hit:
                total += tp/i/n
        return total

    for source in d["sources"]:
        with np.load(matrix / f"{source}.npz") as f:
            indices = f["indices"].tolist()
            scores = f["scores"]
        position = {i: j for j, i in enumerate(indices)}
        counts, pairs = Counter(), defaultdict(list)
        with (detector / source / "predictions.jsonl").open(encoding="utf8") as f:
            for row in map(scored_record, map(json.loads, f)):
                j = position[id_to_index[row["id"]]]
                refs, preds = row["references"], row["predictions"]
                counts.update(a["target"] for a in refs)
                matches, _, _ = match_scored_boxes(refs, preds)
                hits = {pi for _, pi, _ in matches}
                for pi in sorted(range(len(preds)), key=lambda i: -preds[i]["score"]):
                    p = preds[pi]
                    pairs[p["target"]].append((p["score"], pi in hits, j))
        cells = {}
        for c, n in counts.items():
            ci = CLASSES.index(c)
            raw = pairs[c]
            cell = {"reference_boxes": n, "raw_ap50": ap([(s, h) for s, h, _ in raw], n)}
            for recipe in recipes:
                ri = m["recipes"].index(recipe)
                values = []
                for si, seed in enumerate(m["seeds"]):
                    head = scores[ri*len(m["seeds"])+si, :, ci]
                    values.append({"seed": seed, "ap50": ap([(s*float(head[j]), h) for s, h, j in raw], n)})
                cell[recipe] = values
            cells[c] = cell
        result["sources"][source] = cells
    output.write_text(json.dumps(result, indent=2), encoding="utf8")


def rescore(detector):
    path = detector / "report.json"
    report = json.loads(path.read_text(encoding="utf8"))
    for source, data in report["sources"].items():
        with (detector / source / "predictions.jsonl").open(encoding="utf8") as f:
            data["scores"] = score_boxes([scored_record(r) for r in map(json.loads, f)])
    report["scoring_note"] = "Combined-label ambiguous boxes are masked. Other unlabelled pairs remain uncertain."
    path.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    p.add_argument("--sources", nargs="+", default=DEFAULT_SOURCES)
    p.add_argument("--device", default="0")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--limit", type=int, default=1600)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--teacher-detector", type=Path)
    p.add_argument("--fusion-detector", type=Path)
    p.add_argument("--rescore", type=Path)
    p.add_argument("--matrix", type=Path)
    p.add_argument("--cache", type=Path)
    args = p.parse_args()
    if args.rescore:
        rescore(args.rescore)
    elif args.fusion_detector:
        if not args.output or not args.matrix or not args.cache:
            p.error("--fusion-detector requires --output, --matrix and --cache")
        fusion(args.fusion_detector, args.matrix, args.cache, args.output)
    else:
        if not args.output:
            p.error("--output is required")
        run(args.output, args.sources, args.device, args.epochs, args.limit, args.batch, args.teacher_detector)
