"""Compare global and class-targeted ToothVLM proposals on the school pilot."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

from aidl_ml.annotation.evaluation import box_iou
from aidl_ml.annotation.spatial import suppress
from aidl_ml.datasets.manifest import ImageStore
from create_visual_audit import font
from experiment_toothvlm_school import (
    FLOOR,
    postprocess,
    read_json,
    read_rows,
    write_json,
)
from run_dental_teachers_hibogi import (
    NAMES,
    load_toothvlm,
    sha256,
    toothvlm_source_boxes,
    toothvlm_tensor,
)
from run_toothvlm_school_pilot import (
    CHECKPOINT,
    COLORS,
    DEFAULT_INPUT,
    DEFAULT_OUTPUT,
    SHORT,
    review_card,
)

TARGET = "tooth_discoloration"
SIZE = 1024
OUTPUT_NAME = "targeted_discoloration_v2"


def select_target(decoded, class_index, limit):
    """Select one class from decoded [batch, 4 + classes, anchors] before global top-k."""
    import torch

    if decoded.ndim != 3 or decoded.shape[0] != 1 or not 0 <= class_index < decoded.shape[1] - 4 or limit < 1:
        raise ValueError("Expected one image, a valid class index and a positive limit")
    scores = decoded[0, 4 + class_index]
    values, indices = torch.topk(scores, min(limit, scores.numel()))
    boxes = decoded[0, :4].index_select(1, indices).transpose(0, 1)
    labels = torch.full_like(values, class_index)
    return torch.cat((boxes, values[:, None], labels[:, None]), dim=1)


def predict_both(model, image, device):
    import torch

    tensor = toothvlm_tensor(image, SIZE, device)
    head = model.detect_head
    with torch.inference_mode():
        head.stride = head.stride.to(tensor.device)
        global_decoded, raw = head(model.forward_features(tensor))
        if not head.end2end or "one2one" not in raw:
            raise ValueError("Expected the one-to-one evaluation head")
        decoded = head._inference(raw["one2one"])
        target = select_target(decoded, NAMES.index(TARGET), head.max_det)
        peak_index = int(decoded[0, 4 + NAMES.index(TARGET)].argmax().item())
        peak_scores = decoded[0, 4:, peak_index]
        winner = int(peak_scores.argmax().item())
        winner_score = float(peak_scores[winner].item())
        global_rows = global_decoded[0]
        global_rows = global_rows[global_rows[:, 4] >= FLOOR].cpu().tolist()
        target_rows = target[target[:, 4] >= FLOOR].cpu().tolist()
        peak_rows = target[:1].cpu().tolist()
        max_target_score = float(decoded[0, 4 + NAMES.index(TARGET)].max().item())
        above_floor = int((decoded[0, 4 + NAMES.index(TARGET)] >= FLOOR).sum().item())
    return (postprocess(toothvlm_source_boxes(global_rows, image, SIZE)),
            postprocess(toothvlm_source_boxes(target_rows, image, SIZE)),
            max_target_score, above_floor, head.max_det, toothvlm_source_boxes(peak_rows, image, SIZE),
            NAMES[winner], winner_score)


def run(args):
    os.environ["YOLO_CONFIG_DIR"] = str(ROOT / "ml/artifacts/ultra_config")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch

    sample = [r for r in read_json(args.pilot / "sample.json") if r["original_label"] == TARGET]
    original = read_json(args.pilot / "meta.json")
    if (sha256(args.input) != original["input_sha256"] or
            sha256(CHECKPOINT) != original["checkpoint_sha256"] or original["size"] != SIZE):
        raise ValueError("Input, checkpoint or baseline size differs from the pilot")
    output = args.pilot / OUTPUT_NAME
    meta = {"target": TARGET, "size": SIZE, "device": args.device, "score_floor": FLOOR,
            "classwise_nms_iou": 0.5, "input_sha256": original["input_sha256"],
            "checkpoint_sha256": original["checkpoint_sha256"],
            "sample_sha256": sha256(args.pilot / "sample.json"), "torch_version": torch.__version__,
            "selection": "One-to-one class scores before global top-k, per-class top-k at head.max_det",
            "peak": "Unthresholded top target proposal for visual diagnosis only"}
    results = output / "predictions.jsonl"
    if args.resume:
        if read_json(output / "meta.json") != meta:
            raise ValueError("Resume metadata differs")
        prior = read_rows(results)
        if [r["image_id"] for r in prior] != [r["image_id"] for r in sample[:len(prior)]]:
            raise ValueError("Existing predictions are not a sample prefix")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Output must be empty or use --resume")
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "meta.json", meta)
        results.touch(exist_ok=False)
        prior = []
    if len(prior) == len(sample):
        return
    model = load_toothvlm(args.device)
    with ImageStore(args.input) as store, results.open("a", encoding="utf-8") as out:
        for row in sample[len(prior):]:
            with store.image(row["relative_path"]) as image:
                start = time.perf_counter()
                global_preds, target, peak, count, limit, peak_box, winner, winner_score = predict_both(
                    model, image, args.device)
                seconds = time.perf_counter() - start
            record = {"image_id": row["image_id"], "number": row["number"], "global": global_preds,
                      "target": target, "max_target_score": peak, "target_anchors_at_floor": count,
                      "target_limit": limit, "peak_box": peak_box, "peak_winner": winner,
                      "peak_winner_score": winner_score, "seconds": seconds}
            out.write(json.dumps(record, allow_nan=False) + "\n")
            out.flush()
            print(f"Targeted image {row['number']}", flush=True)


def load(args):
    folder = args.pilot / OUTPUT_NAME
    meta = read_json(folder / "meta.json")
    if (meta["sample_sha256"] != sha256(args.pilot / "sample.json") or
            meta["input_sha256"] != sha256(args.input)):
        raise ValueError("Input or sample differs")
    sample = [r for r in read_json(args.pilot / "sample.json") if r["original_label"] == TARGET]
    rows = read_rows(folder / "predictions.jsonl")
    if [r["image_id"] for r in rows] != [r["image_id"] for r in sample]:
        raise ValueError("Targeted results are incomplete")
    return folder, sample, rows


def target_only(predictions, threshold):
    return [p for p in predictions if p["canonical_class"] == TARGET and p["score"] >= threshold]


def folder_candidates(predictions, threshold):
    """Use tooth-related boxes as unverified locations for the supplied folder label."""
    teeth = {"caries", "calculus", TARGET}
    candidates = [p for p in predictions if p["canonical_class"] in teeth and p["score"] >= threshold]
    return [{**p, "source_class": p["canonical_class"], "canonical_class": TARGET, "phrase": TARGET}
            for p in suppress(candidates, threshold=0.5)]


def folder_card(image, row, candidates):
    """Display original detector scores on folder-label candidate boxes."""
    card = review_card(image, row, [], 0.4)
    draw = ImageDraw.Draw(card)
    with ImageOps.contain(image, (388, 248), Image.Resampling.LANCZOS) as fitted:
        left, top = (400 - fitted.width) // 2, 31 + (248 - fitted.height) // 2
        sx, sy = fitted.width / image.width, fitted.height / image.height
    for p in reversed(candidates[:8]):
        x1, y1, x2, y2 = p["box"]
        box = (left + x1 * sx, top + y1 * sy, left + x2 * sx, top + y2 * sy)
        color = COLORS[TARGET]
        draw.rectangle(box, outline=color, width=3)
        tx, ty = max(0, min(box[0], 330)), max(31, box[1] - 16)
        draw.rectangle((tx, ty, tx + 69, ty + 16), fill="#15191e")
        draw.text((tx + 2, ty), f"{SHORT[p['source_class']]} {p['score']:.2f}", font=font(12), fill=color)
    draw.rectangle((0, 283, 399, 329), fill="#20252b")
    draw.text((8, 287), f"{len(candidates)} candidates, scores from source classes", font=font(14), fill="#d6e1ec")
    return card


def compare_boxes(first, second, iou=0.5):
    """Count one-to-one matches between two proposal sets, without ground truth."""
    pairs = sorted(((box_iou(a["box"], b["box"]), i, j) for i, a in enumerate(first)
                    for j, b in enumerate(second)), reverse=True)
    used_a, used_b = set(), set()
    for overlap, i, j in pairs:
        if overlap < iou:
            break
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
    return len(used_a), len(first) - len(used_a), len(second) - len(used_b)


def report(args):
    folder, sample, rows = load(args)
    path = folder / "comparison.json"
    if path.exists():
        raise ValueError("Comparison already exists")
    qwen_path = args.pilot / "qwen_media_v1/results.jsonl"
    qwen = {r["image_id"]: r["prediction"]["status"] for r in read_rows(qwen_path)} if qwen_path.exists() else {}
    summary = {"note": "Proposal agreement and counts are not clinical accuracy. Folder labels have no boxes.",
               "images": len(sample), "thresholds": {}, "per_image_at_0.4": [],
               "peak_winner_counts": dict(Counter(r["peak_winner"] for r in rows))}
    for threshold in (0.1, 0.25, 0.4, 0.6, 0.8):
        stats = {"global_images": 0, "target_images": 0, "global_boxes": 0, "target_boxes": 0,
                 "matched_at_iou_0.5": 0, "global_unmatched": 0, "target_unmatched": 0,
                 "images_with_target_only": [], "images_with_global_only": []}
        for row, result in zip(sample, rows, strict=True):
            first, second = (target_only(result[key], threshold) for key in ("global", "target"))
            matched, a, b = compare_boxes(first, second)
            stats["global_images"] += bool(first)
            stats["target_images"] += bool(second)
            stats["global_boxes"] += len(first)
            stats["target_boxes"] += len(second)
            stats["matched_at_iou_0.5"] += matched
            stats["global_unmatched"] += a
            stats["target_unmatched"] += b
            if second and not first:
                stats["images_with_target_only"].append(row["number"])
            if first and not second:
                stats["images_with_global_only"].append(row["number"])
            if threshold == 0.4:
                summary["per_image_at_0.4"].append({"number": row["number"],
                    "qwen_status": qwen.get(row["image_id"]), "global_boxes": len(first),
                    "target_boxes": len(second), "matched": matched,
                    "max_target_score": result["max_target_score"], "peak_winner": result["peak_winner"],
                    "peak_winner_score": result["peak_winner_score"]})
        summary["thresholds"][str(threshold)] = stats
    write_json(path, summary)
    print(json.dumps(summary["thresholds"], indent=2), flush=True)


def review(args):
    folder, sample, rows = load(args)
    destination = folder / "review"
    if destination.exists():
        raise ValueError("Review already exists")
    destination.mkdir()
    links = []
    with ImageStore(args.input) as store:
        for start in range(0, len(sample), 3):
            batch = list(zip(sample[start:start + 3], rows[start:start + 3], strict=True))
            with Image.new("RGB", (2000, len(batch) * 330), "#101419") as sheet:
                for i, (row, result) in enumerate(batch):
                    with store.image(row["relative_path"]) as image:
                        panels = ([], result["global"], [p for p in result["global"]
                                  if p["canonical_class"] == TARGET], result["target"], result["peak_box"])
                        for j, (name, preds) in enumerate(zip(
                                ("source", "global all classes", "global target only", "target before top-k",
                                 f"forced peak | winner {result['peak_winner']} {result['peak_winner_score']:.2f}"),
                                panels, strict=True)):
                            with review_card(image, row, preds, 0.0 if j == 4 else 0.4) as card:
                                ImageDraw.Draw(card).text((8, 309), name, font=font(14), fill="#8ed6ff")
                                sheet.paste(card, (j * 400, i * 330))
                filename = f"sheet_{start // 3 + 1:02d}.png"
                sheet.save(destination / filename)
            links.append(f'<p><a href="{filename}"><img src="{filename}" alt="Comparison"></a></p>')
    (destination / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>Targeted ToothVLM</title>'
        '<style>body{background:#171c22;color:#eee;font:16px system-ui;margin:2rem}img{width:100%;max-width:2000px}</style>'
        '<h1>Targeted ToothVLM</h1><p>Source, global all classes, global discoloration only, '
        'target before top-k, forced top target even below threshold. Purple indicates discoloration. '
        'Threshold 0.4 except for the diagnostic forced peak.</p>' + "".join(links), encoding="utf-8")
    print(f"Review saved to {destination}", flush=True)


def folder_review(args):
    folder, sample, rows = load(args)
    destination = folder / "folder_candidates_v2"
    if destination.exists():
        raise ValueError("Folder candidate review already exists")
    destination.mkdir()
    summary = {"note": "Exploratory folder-label candidates. Source classes do not establish discoloration.",
               "per_image": [], "thresholds": {}}
    for threshold in (0.1, 0.25, 0.4, 0.6, 0.8):
        candidates = [folder_candidates(r["global"], threshold) for r in rows]
        summary["thresholds"][str(threshold)] = {
            "images": sum(bool(p) for p in candidates), "boxes": sum(map(len, candidates)),
            "source_classes": dict(Counter(p["source_class"] for group in candidates for p in group))}
    for row, result in zip(sample, rows, strict=True):
        candidates = folder_candidates(result["global"], 0.4)
        summary["per_image"].append({"number": row["number"], "boxes": len(candidates),
            "source_classes": dict(Counter(p["source_class"] for p in candidates))})
    write_json(destination / "summary.json", summary)
    links = []
    with ImageStore(args.input) as store:
        for start in range(0, len(sample), 3):
            batch = list(zip(sample[start:start + 3], rows[start:start + 3], strict=True))
            with Image.new("RGB", (1600, len(batch) * 330), "#101419") as sheet:
                for i, (row, result) in enumerate(batch):
                    candidates = folder_candidates(result["global"], 0.4)
                    panels = ([], result["global"], result["target"], candidates)
                    sources = ",".join(sorted({p["source_class"] for p in candidates})) or "none"
                    with store.image(row["relative_path"]) as image:
                        for j, (name, preds) in enumerate(zip(
                                ("source", "global classes", "target before top-k", f"folder candidates | {sources}"),
                                panels, strict=True)):
                            with (folder_card(image, row, preds) if j == 3 else
                                  review_card(image, row, preds, 0.4)) as card:
                                ImageDraw.Draw(card).text((8, 309), name, font=font(14), fill="#8ed6ff")
                                sheet.paste(card, (j * 400, i * 330))
                filename = f"sheet_{start // 3 + 1:02d}.png"
                sheet.save(destination / filename)
            links.append(f'<p><a href="{filename}"><img src="{filename}" alt="Candidate review"></a></p>')
    (destination / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>Folder candidates</title>'
        '<style>body{background:#171c22;color:#eee;font:16px system-ui;margin:2rem}img{width:100%;max-width:1600px}</style>'
        '<h1>Folder-label candidates</h1><p>Source, global classes, target before top-k, unverified folder-label '
        'candidates from tooth-related boxes. Purple marks the folder label. Scores on these boxes '
        'come from the original classes shown in the tags. Threshold 0.4.</p>'
        + "".join(links), encoding="utf-8")
    print(json.dumps(summary["thresholds"], indent=2), flush=True)
    print(f"Review saved to {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    execute = commands.add_parser("run")
    execute.add_argument("--device", default="0")
    execute.add_argument("--resume", action="store_true")
    commands.add_parser("report")
    commands.add_parser("review")
    commands.add_parser("folder-review")
    for command in commands.choices.values():
        command.add_argument("--pilot", type=Path, default=DEFAULT_OUTPUT)
        command.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    args = parser.parse_args()
    try:
        {"run": run, "report": report, "review": review, "folder-review": folder_review}[args.command](args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
