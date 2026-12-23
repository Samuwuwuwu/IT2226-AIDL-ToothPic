"""Audit source supervision and review image-classifier predictions on validation."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from aidl_ml.detection import CLASSES
from aidl_ml.detection.data import sha
from aidl_ml.detection.dataset_export import OFFICIAL_ROOT
from aidl_ml.detection.label_harmonization import same_target_evidence, supervision_role


def write_csv(path, rows):
    if not rows:
        raise ValueError("No rows to write")
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def policy_audit(root, output):
    groups = defaultdict(lambda: {"boxes": 0, "images": set(), "areas": []})
    with (root / "manifest.jsonl").open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            if row.get("status") != "accepted" or row["split"] not in ("train", "valid"):
                continue
            seen = set()
            for annotation in row["annotations"]:
                for evidence in same_target_evidence(annotation):
                    key = (row["split"], evidence.get("source", ""), evidence["target"],
                           evidence.get("original_label", ""), evidence.get("mapping", ""),
                           supervision_role(evidence))
                    identity = (key, tuple(evidence["box"]))
                    if identity in seen:
                        continue
                    seen.add(identity)
                    x1, y1, x2, y2 = evidence["box"]
                    group = groups[key]
                    group["boxes"] += 1
                    group["images"].add(row["image_id"])
                    group["areas"].append((x2 - x1) * (y2 - y1))
    rows = [{"split": split, "source": source, "class": cls, "original_label": label,
             "mapping": mapping, "role": role, "boxes": group["boxes"],
             "images": len(group["images"]), "median_image_area": median(group["areas"])}
            for (split, source, cls, label, mapping, role), group in sorted(groups.items())]
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "source_policy.csv", rows)
    (output / "settings.json").write_text(json.dumps({"manifest_sha256": sha(root / "manifest.jsonl"),
        "policy_sha256": sha(Path(__import__("aidl_ml.detection.label_harmonization", fromlist=["__file__"]).__file__)),
        "notes": "Aligned same-target evidence is counted once per photo and box. Roles are proposed "
                 "training uses, not clinical verification. Sources can overlap. Test was not examined."
    }, indent=2) + "\n", encoding="utf8")


def auc(pairs):
    """Rank AUC, grouping ties and returning None for a single outcome."""
    positive = sum(y for _, y in pairs)
    negative = len(pairs) - positive
    if not positive or not negative:
        return None
    pairs = sorted(pairs)
    below = index = 0
    wins = 0.0
    while index < len(pairs):
        end = index
        hits = 0
        while end < len(pairs) and pairs[end][0] == pairs[index][0]:
            hits += pairs[end][1]
            end += 1
        negatives = end - index - hits
        wins += hits * (below + negatives / 2)
        below += negatives
        index = end
    return wins / (positive * negative)


def source_scores(records, scores, primary):
    from aidl_ml.detection.image_classifier import average_precision

    groups = defaultdict(list)
    for row, score in zip(records, scores, strict=True):
        for i, cls in enumerate(CLASSES):
            if cls not in row["ambiguous"]:
                groups[primary[row["id"]], cls].append((score[i], int(cls in row["positive"])))
    result = {}
    for (source, cls), pairs in groups.items():
        positive = sum(y for _, y in pairs)
        negative = len(pairs) - positive
        if positive >= 5 and negative >= 5:
            result[source, cls] = {"positive": positive, "unlabelled": negative,
                                  "ap": average_precision(pairs), "auc": auc(pairs)}
    return result


def review_sample(root, output):
    """Create an unverified, family-distinct visual sample from frozen validation."""
    from review_canonical_predictions import sheet

    provenance = json.loads((root / "provenance.json").read_text(encoding="utf8"))
    records, paths, groups = {}, {}, {}
    with (root / "manifest.jsonl").open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            if row.get("status") == "accepted" and row["split"] == "valid":
                ident = row["image_id"]
                records[ident] = {"annotations": row["annotations"], "predictions": []}
                paths[ident] = Path(provenance[ident]["image_path"])
                groups[ident] = row["split_group_id"]
    used, selected = set(), []
    for cls in (*CLASSES, "random"):
        candidates = []
        for ident, record in records.items():
            indexes = [i for i, a in enumerate(record["annotations"]) if a["target"] == cls]
            if cls == "random" or indexes:
                rank = hashlib.sha256(f"42:{cls}:{ident}".encode()).digest()
                candidates.append((rank, ident, indexes[0] if indexes else None))
        limit = 35 if cls == "random" else 15
        items = []
        for _, ident, index in sorted(candidates):
            if groups[ident] in used:
                continue
            used.add(groups[ident])
            item = {"id": ident, "class": cls, "cohort": "reference review", "annotation": index,
                    "prediction": None, "source": "+".join(provenance[ident]["sources"])}
            items.append(item)
            if len(items) == limit:
                break
        selected.append((cls, items))
    output.mkdir(parents=True, exist_ok=False)
    for cls, items in selected:
        for start in range(0, len(items), 6):
            sheet(items[start:start + 6], records, paths, output / f"{cls}_{start // 6 + 1:02d}.jpg",
                  f"Unverified validation sample | {cls}")
    (output / "selection.json").write_text(json.dumps({"manifest_sha256": sha(root / "manifest.jsonl"),
        "seed": 42, "status": "unverified visual sample", "items": [item for _, items in selected for item in items]
    }, indent=2) + "\n", encoding="utf8")


def plot_results(run, output):
    """Plot saved validation AP by epoch and class using the same label policy."""
    from aidl_ml.detection.diagnostics import font
    from PIL import Image, ImageDraw

    if output.exists():
        raise FileExistsError(output)
    report = json.loads((run / "metrics.json").read_text(encoding="utf8"))
    classifier = report["harmonized"]
    detector = report["detector"]["harmonized"]
    image = Image.new("RGB", (1240, 725), "#f2f5f7")
    draw = ImageDraw.Draw(image)
    ink, muted, grid = "#18313d", "#526875", "#dce5e9"
    blue, orange = "#087f8c", "#b86b22"
    draw.text((32, 18), "ToothPic | Image-level label agreement", font=font(30), fill=ink)
    draw.text((33, 61), "Frozen validation | unlabelled findings are weak negatives", font=font(17), fill=muted)
    for box in ((30, 105, 605, 668), (625, 105, 1210, 668)):
        draw.rounded_rectangle(box, 12, fill="white")
    draw.text((49, 123), "Macro AP by epoch", font=font(21), fill=ink)
    draw.text((643, 123), "AP by class", font=font(21), fill=ink)
    left, right, top, bottom = 92, 572, 180, 610
    for tick in range(6):
        y = bottom - (bottom - top) * tick / 5
        draw.line((left, y, right, y), fill=grid, width=2)
        draw.text((left - 8, y), f"{tick / 5:.1f}", font=font(15), fill=muted, anchor="rm")
    history = report["history"]
    points = [(left + (right - left) * (i / max(1, len(history) - 1)),
               bottom - (bottom - top) * row["macro_ap"]) for i, row in enumerate(history)]
    y = bottom - (bottom - top) * detector["macro_ap"]
    draw.line((left, y, right, y), fill=orange, width=3)
    if len(points) > 1:
        draw.line(points, fill=blue, width=4)
    for (x, y), row in zip(points, history):
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=blue)
        draw.text((x, bottom + 9), str(row["epoch"]), font=font(13), fill=muted, anchor="mt")
    x0, x1 = 840, 1176
    for i, cls in enumerate(CLASSES):
        y = 172 + i * 64
        draw.text((646, y + 8), cls.replace("_", " "), font=font(15), fill=ink)
        for j, (report, color) in enumerate(((classifier, blue), (detector, orange))):
            value = report["classes"][cls]["ap"]
            yy = y + j * 20
            draw.rectangle((x0, yy, x0 + (x1 - x0) * value, yy + 12), fill=color)
            draw.text((x0 + (x1 - x0) * value + 5, yy - 3), f"{value:.2f}", font=font(12), fill=ink)
    draw.rectangle((50, 640, 64, 653), fill=blue)
    draw.text((71, 637), "Classifier", font=font(15), fill=ink)
    draw.rectangle((174, 640, 188, 653), fill=orange)
    draw.text((195, 637), "Detector", font=font(15), fill=ink)
    draw.text((33, 687), "Dataset agreement only. Source mix and missing labels affect these scores.",
              font=font(15), fill=muted)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, optimize=True)


def heatmaps(run, records, scores, output, device):
    import torch
    from aidl_ml.detection.image_classifier import MEAN, STD, image_tensor
    from PIL import Image, ImageDraw
    from torchvision.transforms import functional as tf

    output.mkdir(parents=True, exist_ok=False)
    from aidl_ml.detection.image_inference import load_classifier

    model = load_classifier(run, device)
    cards, selected = [], []
    for i, cls in enumerate(CLASSES):
        for state in ("positive", "unlabelled"):
            candidates = [j for j, r in enumerate(records) if cls not in r["ambiguous"]
                          and (cls in r["positive"]) == (state == "positive")]
            if not candidates:
                continue
            j = max(candidates, key=lambda k: scores[k][i])
            row = records[j]
            x = image_tensor(row["path"], 224, False).unsqueeze(0).to(device).requires_grad_()
            activations = []
            hook = model.layer4[-1].register_forward_hook(lambda _, __, out, saved=activations: saved.append(out))
            try:
                logit = model(x)[0, i]
                gradient = torch.autograd.grad(logit, activations[0])[0]
            finally:
                hook.remove()
            cam = (gradient.mean((2, 3), keepdim=True) * activations[0]).sum(1, keepdim=True).relu()
            cam = torch.nn.functional.interpolate(cam, (224, 224), mode="bilinear", align_corners=False)[0, 0]
            cam = (cam / cam.max().clamp_min(1e-8)).detach().cpu()
            pixels = (x[0].detach().cpu() * torch.tensor(STD)[:, None, None]
                      + torch.tensor(MEAN)[:, None, None]).clamp(0, 1)
            photo = tf.to_pil_image(pixels)
            colors = torch.stack((cam, (1 - (2 * cam - 1).abs()).clamp(0, 1), 1 - cam))
            overlay = Image.blend(photo, tf.to_pil_image(colors), 0.4)
            card = Image.new("RGB", (448, 254), "#17212b")
            card.paste(photo, (0, 0))
            card.paste(overlay, (224, 0))
            ImageDraw.Draw(card).text((5, 231), f"{cls} | {state} | {scores[j][i]:.3f}", fill="white")
            cards.append(card)
            selected.append({"image_id": row["id"], "class": cls, "state": state, "score": scores[j][i]})
    for start in range(0, len(cards), 6):
        sheet = Image.new("RGB", (896, 762), "#101820")
        for j, card in enumerate(cards[start:start + 6]):
            sheet.paste(card, ((j % 2) * 448, (j // 2) * 254))
        sheet.save(output / f"gradcam_{start // 6 + 1:02d}.jpg", quality=90)
    (output / "selection.json").write_text(json.dumps(selected, indent=2) + "\n", encoding="utf8")


def review(run, detector, output, heatmap_output, device):
    from aidl_ml.detection.checkpoint_provenance import verify_checkpoint
    from aidl_ml.detection.image_classifier import load_records
    from aidl_ml.detection.image_metrics import image_records
    from ultralytics import YOLO

    report = json.loads((run / "metrics.json").read_text(encoding="utf8"))
    if (report["manifest_sha256"] != sha(OFFICIAL_ROOT / "manifest.jsonl")
            or report["checkpoint_sha256"] != sha(run / "best.pt")):
        raise ValueError("Classifier checkpoint or manifest changed")
    records = load_records(OFFICIAL_ROOT, ("valid",))["valid"]
    ids_sha = hashlib.sha256("\n".join(r["id"] for r in records).encode()).hexdigest()
    if ids_sha != report["validation_ids_sha256"]:
        raise ValueError("Validation population changed")
    scores = json.loads((run / "best_predictions.json").read_text(encoding="utf8"))
    primary = {}
    with (OFFICIAL_ROOT / "manifest.jsonl").open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            if row.get("status") == "accepted" and row["split"] == "valid":
                primary[row["image_id"]] = row["primary_source"]
    verify_checkpoint(detector)
    model = YOLO(str(detector))
    detector_scores = {r["image_id"]: [r["max_scores"].get(c, 0.0) for c in CLASSES]
                       for r in image_records(model, OFFICIAL_ROOT / "dataset.yaml", "val", .001, device, 640, 16)}
    if set(detector_scores) != {r["id"] for r in records}:
        raise ValueError("Detector validation population changed")
    classifier = source_scores(records, scores, primary)
    baseline = source_scores(records, [detector_scores[r["id"]] for r in records], primary)
    rows = [{"source": source, "class": cls, **values, "detector_ap": baseline[source, cls]["ap"],
             "detector_auc": baseline[source, cls]["auc"]} for (source, cls), values in sorted(classifier.items())]
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "within_source.csv", rows)
    (output / "settings.json").write_text(json.dumps({"manifest_sha256": report["manifest_sha256"],
        "classifier_sha256": report["checkpoint_sha256"], "detector_sha256": sha(detector),
        "validation_ids_sha256": ids_sha, "minimum_positive_and_unlabelled": 5,
        "notes": "Groups use the selected photo's primary source. Unlabelled findings are weak negatives. "
                 "AUC and AP describe label agreement and do not establish clinical accuracy."
    }, indent=2) + "\n", encoding="utf8")
    if heatmap_output:
        heatmaps(run, records, scores, heatmap_output, "cuda" if device == "0" else device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-audit", action="store_true")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--detector", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--heatmaps", type=Path)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    if args.plot and args.run:
        plot_results(args.run, args.output)
    elif args.sample:
        review_sample(OFFICIAL_ROOT, args.output)
    elif args.policy_audit:
        policy_audit(OFFICIAL_ROOT, args.output)
    elif args.run and args.detector:
        review(args.run, args.detector, args.output, args.heatmaps, args.device)
    else:
        parser.error("Use --sample, --policy-audit, --plot with --run, or --run with --detector")


if __name__ == "__main__":
    main()
