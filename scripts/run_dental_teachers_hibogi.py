"""Run and review dental teachers on the fixed HI Bogi benchmark.

The external checkpoints and source trees are local, gitignored assets. See
docs/data/DATASETS.md for provenance and reproduction notes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

from aidl_ml.annotation.evaluation import box_iou
from aidl_ml.annotation.schemas import clip_xyxy, xywh_to_xyxy
from aidl_ml.annotation.spatial import region_halves, source_box, suppress, tiles
from aidl_ml.datasets.manifest import ImageStore
from create_visual_audit import card, save_sheet
from evaluate_hibogi_benchmark import (
    coco_metrics,
    operating_metrics,
    select_predictions,
)

NAMES = ("caries", "calculus", "mouth_ulcer", "tooth_discoloration")
CACHE = ROOT / "ml/artifacts"
BENCHMARK = ROOT / "data/external/hibogi/benchmark_v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_toothvlm(device: str):
    """Load the matching source architecture with the published state dict."""
    sys.path.insert(0, str(CACHE / "dinov3_source"))
    sys.path.insert(0, str(CACHE / "toothvlm_source/new_dinoyolo_src"))
    from types import SimpleNamespace

    import torch
    from dinov3.hub.backbones import dinov3_vitb16
    from model.yolov10_dinov3 import YOLOv10WithDinoV3

    if device.isdigit():
        device = f"cuda:{device}"
    checkpoint = torch.load(CACHE / "teacher_checkpoints/toothvlm_dinov3.pth",
                            map_location="cpu", weights_only=True)
    config = SimpleNamespace(EPOCHS=1, CLASS_WEIGHTS=[1.0] * 4,
                             DINO_MEAN=[0.485, 0.456, 0.406], DINO_STD=[0.229, 0.224, 0.225],
                             CONF_THRESHOLD=0.001)
    model = YOLOv10WithDinoV3(dinov3_vitb16(pretrained=False), embed_dim=768,
                              num_classes=4, out_indices=(5, 8, 11), config=config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    # Recent Ultralytics versions require explicitly selecting the one-to-one head.
    model.detect_head.end2end = True
    model.eval().to(device)
    return model


def toothvlm_tensor(image, size, device):
    from PIL import Image
    from torchvision.transforms.functional import pil_to_tensor

    if device.isdigit():
        device = f"cuda:{device}"
    ratio = min(size / image.width, size / image.height)
    width, height = round(image.width * ratio), round(image.height * ratio)
    pad_x, pad_y = (size - width) / 2, (size - height) / 2
    with (image.resize((width, height), Image.Resampling.BILINEAR) as resized,
          Image.new("RGB", (size, size), (114, 114, 114)) as canvas):
        canvas.paste(resized, (round(pad_x), round(pad_y)))
        tensor = pil_to_tensor(canvas).float().unsqueeze(0).to(device) / 255
    return tensor


def toothvlm_source_boxes(detections, image, size):
    ratio = min(size / image.width, size / image.height)
    pad_x = (size - round(image.width * ratio)) / 2
    pad_y = (size - round(image.height * ratio)) / 2
    result = []
    for x1, y1, x2, y2, score, label in detections:
        box = clip_xyxy(((x1 - pad_x) / ratio, (y1 - pad_y) / ratio,
                         (x2 - pad_x) / ratio, (y2 - pad_y) / ratio), image.width, image.height)
        if box is not None and int(label) in range(len(NAMES)):
            name = NAMES[int(label)]
            result.append({"box": box, "score": score, "phrase": name, "canonical_class": name})
    return result


def toothvlm_predictor(size: int, device: str):
    import torch

    model = load_toothvlm(device)

    def predict(image):
        tensor = toothvlm_tensor(image, size, device)
        with torch.inference_mode():
            detections = model(tensor, conf_threshold=0.001)[0].cpu().tolist()
        return toothvlm_source_boxes(detections, image, size)

    return predict


def yolo_predictor(size: int, device: str):
    from ultralytics import YOLO

    model = YOLO(str(CACHE / "teacher_checkpoints/dental_yolo11m.pt"))
    if model.names != {0: "d", 1: "D"}:
        raise ValueError(f"Unexpected YOLO class mapping {model.names}")

    def predict(image):
        result = model.predict(image, imgsz=size, device=device, conf=0.001, iou=0.7,
                               agnostic_nms=True, max_det=300, verbose=False, save=False)[0]
        return [{"box": box, "score": score, "phrase": ("primary_decay", "permanent_decay")[int(label)],
                 "canonical_class": "caries"}
                for box, score, label in zip(result.boxes.xyxy.cpu().tolist(),
                                             result.boxes.conf.cpu().tolist(),
                                             result.boxes.cls.cpu().tolist(), strict=True)]

    return predict


def geometry_diagnostics(ids, rows, refs, threshold):
    """Describe overlap failures per reference; predictions may be reused here."""
    from collections import Counter

    counts, classes = Counter(), Counter()
    by_id = {row["image_id"]: row["predictions"] for row in rows}

    def oversized_cover(box, ref):
        intersection = max(0, min(box[2], ref[2]) - max(box[0], ref[0])) * max(
            0, min(box[3], ref[3]) - max(box[1], ref[1]))
        box_area = (box[2] - box[0]) * (box[3] - box[1])
        ref_area = (ref[2] - ref[0]) * (ref[3] - ref[1])
        return ref_area > 0 and intersection >= 0.8 * ref_area and box_area >= 2 * ref_area

    for image_id in ids:
        predictions = [p for p in by_id[image_id] if p["score"] >= threshold]
        classes.update(p["canonical_class"] for p in predictions)
        caries = [p["box"] for p in predictions if p["canonical_class"] == "caries"]
        other = [p["box"] for p in predictions if p["canonical_class"] != "caries"]
        for ref in refs.get(image_id, []):
            box = ref["box"]
            best = max((box_iou(p, box) for p in caries), default=0)
            if best >= 0.5:
                counts["caries_iou_at_least_50"] += 1
            elif any(box_iou(p, box) >= 0.5 for p in other):
                counts["other_class_iou_at_least_50"] += 1
            elif any(oversized_cover(p, box) for p in caries):
                counts["oversized_caries_covers_reference"] += 1
            elif best >= 0.1:
                counts["caries_iou_10_to_50"] += 1
            else:
                counts["no_caries_iou_at_least_10"] += 1
    return {"per_reference_overlap": dict(counts), "predicted_class_counts": dict(classes)}


def predict_crops(predictor, image, bounds):
    predictions = []
    for bound in bounds:
        with image.crop(bound) as crop:
            for prediction in predictor(crop):
                if (box := source_box(prediction["box"], bound)) is not None:
                    predictions.append({**prediction, "box": box})
    if len(bounds) > 1:
        classes = sorted({p["canonical_class"] for p in predictions})
        predictions = [p for name in classes for p in suppress(
            (p for p in predictions if p["canonical_class"] == name), threshold=0.5)]
        predictions.sort(key=lambda p: p["score"], reverse=True)
    return predictions


def predict(args):
    import os

    os.environ["YOLO_CONFIG_DIR"] = str(CACHE / "ultra_config")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch

    size = args.size or (1280 if args.model == "yolo" else 1024)
    if size <= 0 or size % 32:
        raise ValueError("Image size must be a positive multiple of 32")
    manifest_path = args.benchmark / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))["images"]
    if args.pilot_only:
        manifest = [item for item in manifest if item["pilot"]]
    if args.limit:
        manifest = manifest[:args.limit]
    if args.crop and not args.pilot_only:
        raise ValueError("Crop experiments use the fixed pilot only")
    regions = None
    if args.crop in {"mouth", "halves"}:
        region_meta = json.loads(args.regions.with_suffix(".meta.json").read_text(encoding="utf-8"))
        if region_meta["teacher"] != "dino" or region_meta["manifest_sha256"] != sha256(manifest_path):
            raise ValueError("Mouth regions do not match the benchmark")
        regions = {row["image_id"]: row["mouth"] for row in
                   (json.loads(line) for line in args.regions.read_text(encoding="utf-8").splitlines())}
        if not {item["id"] for item in manifest} <= set(regions):
            raise ValueError("Mouth regions are incomplete")
    checkpoint = CACHE / "teacher_checkpoints" / ("dental_yolo11m.pt" if args.model == "yolo" else "toothvlm_dinov3.pth")
    metadata = {"model": args.model, "size": size, "device": args.device, "limit": args.limit,
                "checkpoint_sha256": sha256(checkpoint), "manifest_sha256": sha256(manifest_path),
                "torch_version": torch.__version__, "score_floor": 0.001,
                "toothvlm_source": "A1C1NY/dinoV3_ToothVLM@619d30ba09bc6e3dfbf215c0e9ec2f515d62e02b",
                "dinov3_source": "facebookresearch/dinov3@6876159a11b4df116f30f667f8c9888617df0751"}
    if args.pilot_only:
        metadata["pilot_only"] = True
    if args.crop:
        metadata["crop"] = args.crop
        if regions is not None:
            metadata["regions_sha256"] = sha256(args.regions)
    meta_path = args.output.with_suffix(".meta.json")
    if args.resume:
        if not args.output.exists() or not meta_path.exists():
            raise ValueError("Resume requires existing output and metadata")
        if json.loads(meta_path.read_text(encoding="utf-8")) != metadata:
            raise ValueError("Resume metadata differs")
        done = {json.loads(line)["image_id"] for line in args.output.read_text(encoding="utf-8").splitlines()}
    else:
        if args.output.exists() or meta_path.exists():
            raise ValueError("Output already exists")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        args.output.touch(exist_ok=False)
        done = set()
    predictor = (yolo_predictor if args.model == "yolo" else toothvlm_predictor)(size, args.device)
    cuda = str(args.device) != "cpu"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    with ImageStore(args.benchmark / "images.zip") as store, args.output.open("a", encoding="utf-8") as out:
        for index, item in enumerate(manifest, 1):
            if item["id"] in done:
                continue
            with store.image(item["file_name"]) as image:
                if cuda:
                    torch.cuda.synchronize()
                start = time.perf_counter()
                if args.crop:
                    if args.crop == "tiles":
                        bounds = tiles(image.size)
                    else:
                        bounds = [tuple(region["bounds"]) for region in regions[item["id"]]]
                        if args.crop == "halves":
                            bounds = [half for bound in bounds for half in region_halves(bound)]
                    predictions = predict_crops(predictor, image, bounds)
                else:
                    predictions = predictor(image)
                if cuda:
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
            out.write(json.dumps({"image_id": item["id"], "predictions": predictions, "seconds": elapsed},
                                 allow_nan=False) + "\n")
            out.flush()
            if index % 25 == 0 or index == len(manifest):
                print(f"{args.model}: {index}/{len(manifest)}", flush=True)
    if cuda:
        print(f"Peak allocated GPU memory {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB", flush=True)


def report(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Report directory must be new or empty")
    manifest_path = args.benchmark / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))["images"]
    reference = json.loads((args.benchmark / "reference.coco.json").read_text(encoding="utf-8"))
    images = {item["id"]: item for item in reference["images"]}
    refs = defaultdict(list)
    for a in reference["annotations"]:
        refs[a["image_id"]].append({"bbox": a["bbox"], "box": xywh_to_xyxy(a["bbox"]), "grade": a["icdas"]})
    ids = set(images)
    pilot = {item["id"] for item in manifest if item["pilot"]}
    remainder = ids - pilot
    cohorts = {name: {i["id"] for i in manifest if i["cohort"] == name} for name in ("drive", "mild", "d0")}
    runs, metrics = {}, {}
    for spec in args.run:
        name, sep, filename = spec.partition("=")
        if not sep or name not in {"yolo", "toothvlm"} or name in runs:
            raise ValueError("Use unique yolo=PATH and toothvlm=PATH runs")
        path = Path(filename)
        meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        if (meta["model"] != name or meta["manifest_sha256"] != sha256(manifest_path)
                or meta["limit"] or meta.get("pilot_only")):
            raise ValueError(f"Invalid metadata for {name}")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if len(rows) != len(ids) or {r["image_id"] for r in rows} != ids:
            raise ValueError(f"Incomplete run for {name}")
        ranked = {r["image_id"]: select_predictions(r["predictions"], "strict") for r in rows}

        def at_threshold(subset, threshold, ranked=ranked):
            selected = {i: [p for p in ranked[i] if p["rank"] >= threshold] for i in subset}
            return operating_metrics(subset, selected, refs, 0.5)

        thresholds = [0.001, 0.005, 0.01, 0.02] + [i / 20 for i in range(1, 20)]
        threshold, pilot_metrics = max(((t, at_threshold(pilot, t)) for t in thresholds),
                                       key=lambda pair: (pair[1]["f1"] or 0, pair[1]["precision"] or 0, pair[0]))
        chosen = {i: [p for p in ranked[i] if p["rank"] >= threshold] for i in ids}
        runs[name] = chosen
        times = [r["seconds"] for r in rows]
        metrics[name] = {"metadata": meta, "threshold_selected_on_pilot": threshold,
                         "seconds_total": sum(times), "seconds_median": statistics.median(times),
                         "pilot_iou50": pilot_metrics, "full_ap": coco_metrics(ids, images, ranked, refs),
                         "remainder_ap": coco_metrics(remainder, images, ranked, refs),
                         "remainder_iou50": at_threshold(remainder, threshold),
                         "remainder_iou75": operating_metrics(remainder, chosen, refs, 0.75),
                         "geometry_diagnostics": geometry_diagnostics(remainder, rows, refs, threshold),
                         "cohorts_iou50": {k: at_threshold(v & remainder, threshold) for k, v in cohorts.items()}}
    if set(runs) != {"yolo", "toothvlm"}:
        raise ValueError("Both model runs are required")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps({"images": len(ids), "pilot": len(pilot),
        "remainder": len(remainder), "reference_boxes": sum(map(len, refs.values())), "runs": metrics}, indent=2)
        + "\n", encoding="utf-8")
    make_sheets(args.output, args.benchmark, manifest, runs, refs, remainder)
    print(json.dumps({name: {"full_ap": m["full_ap"], "threshold": m["threshold_selected_on_pilot"],
                            "remainder_iou50": m["remainder_iou50"]} for name, m in metrics.items()}, indent=2))


def make_sheets(output, benchmark, manifest, runs, refs, remainder):
    rng = random.Random(42)
    by_id = {i["id"]: i for i in manifest}
    chosen = []
    for cohort in ("drive", "mild", "d0"):
        pool = sorted(i for i in remainder if by_id[i]["cohort"] == cohort)
        chosen.extend((i, "seeded sample") for i in rng.sample(pool, min(4, len(pool))))
    used = {i for i, _ in chosen}
    for name in ("yolo", "toothvlm"):
        def error(i, name=name):
            m = operating_metrics({i}, runs[name], refs, 0.5)
            return m["fp"] + m["fn"], -i

        worst = sorted(remainder - used, key=error, reverse=True)[:4]
        chosen.extend((i, f"high {name} box error") for i in worst)
        used.update(worst)
    links, cards = [], []
    with ImageStore(benchmark / "images.zip") as store:
        for index, (image_id, reason) in enumerate(chosen, 1):
            with store.image(by_id[image_id]["file_name"]) as image:
                boxes = [r["box"] for r in refs[image_id]]
                cards.append(card(image, f"#{image_id} reference", boxes,
                                  detail=f"{by_id[image_id]['cohort']} | {reason} | {len(boxes)} boxes"))
                for name in ("yolo", "toothvlm"):
                    preds = runs[name][image_id]
                    m = operating_metrics({image_id}, runs[name], refs, 0.5)
                    cards.append(card(image, f"#{image_id} {name}", [p["box"] for p in preds[:8]],
                                      detail=f"{len(preds)} boxes, top 8 shown | TP {m['tp']} FP {m['fp']} FN {m['fn']}"))
            if index % 2 == 0 or index == len(chosen):
                filename = f"sheet_{(index + 1) // 2:02d}.png"
                save_sheet(output / filename, cards, 3)
                links.append(f'<p><a href="{filename}">{filename}</a></p><img src="{filename}" alt="Box comparison">')
                cards = []
    (output / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>HI Bogi review</title>'
        '<style>body{font:16px system-ui;background:#171c22;color:#eee;margin:2rem}img{width:100%;max-width:1440px}'
        'a{color:#8ed6ff}</style><h1>HI Bogi box review</h1><p>Thresholds selected on the pilot. '
        'First sheets show seeded samples, followed by high-error cases.</p>' + "".join(links), encoding="utf-8")


def pilot_report(args):
    """Compare input sizes on the fixed pilot without selecting on the remainder."""
    manifest_path = args.benchmark / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))["images"]
    reference = json.loads((args.benchmark / "reference.coco.json").read_text(encoding="utf-8"))
    images = {item["id"]: item for item in reference["images"]}
    refs = defaultdict(list)
    for a in reference["annotations"]:
        refs[a["image_id"]].append({"bbox": a["bbox"], "box": xywh_to_xyxy(a["bbox"]), "grade": a["icdas"]})
    pilot = {item["id"] for item in manifest if item["pilot"]}
    results = {}

    def crop_coverage(meta):
        crop = meta.get("crop")
        if not crop:
            return None
        regions = {}
        if crop != "tiles":
            if meta["regions_sha256"] != sha256(args.regions):
                raise ValueError("Mouth region hash does not match the run")
            regions = {r["image_id"]: r["mouth"] for r in
                       (json.loads(line) for line in args.regions.read_text(encoding="utf-8").splitlines())}
        covered = total = 0
        for image_id in pilot:
            if crop == "tiles":
                bounds = tiles((images[image_id]["width"], images[image_id]["height"]))
            else:
                bounds = [tuple(r["bounds"]) for r in regions[image_id]]
                if crop == "halves":
                    bounds = [half for bound in bounds for half in region_halves(bound)]
            for ref in refs.get(image_id, []):
                x1, y1, x2, y2 = ref["box"]
                area = (x2 - x1) * (y2 - y1)
                fraction = max((max(0, min(x2, b[2]) - max(x1, b[0]))
                                * max(0, min(y2, b[3]) - max(y1, b[1])) / area
                                for b in bounds), default=0)
                total += 1
                covered += fraction >= 0.8
        return {"references": total, "covered": covered, "fraction": covered / total if total else None}

    for spec in args.run:
        name, sep, filename = spec.partition("=")
        if not sep or not name or name in results:
            raise ValueError("Use unique NAME=PATH runs")
        path = Path(filename)
        meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        if meta["manifest_sha256"] != sha256(manifest_path) or meta["limit"]:
            raise ValueError(f"Invalid metadata for {name}")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        by_id = {row["image_id"]: row for row in rows}
        expected = pilot if meta.get("pilot_only") else set(images)
        if len(rows) != len(expected) or set(by_id) != expected:
            raise ValueError(f"Incomplete run for {name}")
        ranked = {i: select_predictions(by_id[i]["predictions"], "strict") for i in pilot}
        def measure(threshold, ranked=ranked):
            return operating_metrics(pilot, {i: [p for p in ranked[i] if p["rank"] >= threshold]
                                             for i in pilot}, refs, 0.5)
        thresholds = [0.001, 0.005, 0.01, 0.02] + [i / 20 for i in range(1, 20)]
        threshold, fixed = max(((t, measure(t)) for t in thresholds),
                               key=lambda pair: (pair[1]["f1"] or 0, pair[1]["precision"] or 0, pair[0]))
        results[name] = {"metadata": meta, "ap": coco_metrics(pilot, images, ranked, refs),
                         "pilot_selected_threshold": threshold, "pilot_iou50": fixed,
                         "crop_coverage_80": crop_coverage(meta),
                         "median_seconds": statistics.median(by_id[i]["seconds"] for i in pilot)}
    if args.output.exists():
        raise ValueError("Output already exists")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"images": len(pilot), "runs": results}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: {"ap50": r["ap"]["ap50"], "ap50_95": r["ap"]["ap50_95"],
                            "f1": r["pilot_iou50"]["f1"], "seconds": r["median_seconds"]}
                      for name, r in results.items()}, indent=2))


def source_sanity(args):
    """Check YOLO on locally downloaded, paired YOLO-format source samples."""
    import os

    from PIL import Image

    os.environ["YOLO_CONFIG_DIR"] = str(CACHE / "ultra_config")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    if args.output.exists():
        raise ValueError("Output already exists")
    predict_image = yolo_predictor(args.size, args.device)
    images, refs, predictions = {}, {}, {}
    for image_id, path in enumerate(sorted(args.input.glob("sample_*.jpg")), 1):
        with Image.open(path) as image:
            width, height = image.size
            images[image_id] = {"id": image_id, "file_name": path.name, "width": width, "height": height}
            refs[image_id] = []
            for line in path.with_suffix(".txt").read_text(encoding="utf-8").splitlines():
                label, x, y, w, h = map(float, line.split())
                if label not in (0, 1):
                    raise ValueError(f"Unexpected source label {label}")
                bbox = [(x - w / 2) * width, (y - h / 2) * height, w * width, h * height]
                refs[image_id].append({"bbox": bbox, "box": xywh_to_xyxy(bbox), "grade": "decay"})
            with image.convert("RGB") as rgb:
                predictions[image_id] = select_predictions(predict_image(rgb), "strict")
    if not images:
        raise ValueError("No sample_*.jpg files found")
    ids = set(images)
    selected = {i: [p for p in predictions[i] if p["rank"] >= 0.1] for i in ids}
    result = {"images": len(ids), "reference_boxes": sum(map(len, refs.values())),
              "ap": coco_metrics(ids, images, predictions, refs),
              "iou50_at_0_1": operating_metrics(ids, selected, refs, 0.5)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("predict")
    run.add_argument("--model", choices=("yolo", "toothvlm"), required=True)
    run.add_argument("--size", type=int)
    run.add_argument("--device", default="0")
    subset = run.add_mutually_exclusive_group()
    subset.add_argument("--limit", type=int)
    subset.add_argument("--pilot-only", action="store_true")
    run.add_argument("--crop", choices=("mouth", "halves", "tiles"))
    run.add_argument("--regions", type=Path, default=ROOT / "data/annotations/hibogi_anatomy_v2/dino_regions.jsonl")
    run.add_argument("--resume", action="store_true")
    analysis = commands.add_parser("report")
    analysis.add_argument("--run", action="append", required=True, metavar="MODEL=JSONL")
    pilot = commands.add_parser("pilot-report")
    pilot.add_argument("--run", action="append", required=True, metavar="NAME=JSONL")
    pilot.add_argument("--regions", type=Path, default=ROOT / "data/annotations/hibogi_anatomy_v2/dino_regions.jsonl")
    sanity = commands.add_parser("source-sanity")
    sanity.add_argument("--input", type=Path, required=True)
    sanity.add_argument("--size", type=int, default=1280)
    sanity.add_argument("--device", default="0")
    sanity.add_argument("--output", type=Path, required=True)
    for command in (run, analysis, pilot):
        command.add_argument("--benchmark", type=Path, default=BENCHMARK)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if getattr(args, "limit", None) is not None and args.limit < 1:
        parser.error("Limit must be positive")
    {"predict": predict, "report": report, "pilot-report": pilot_report,
     "source-sanity": source_sanity}[args.command](args)


if __name__ == "__main__":
    main()
