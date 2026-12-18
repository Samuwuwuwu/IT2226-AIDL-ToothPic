"""Ask a local Ollama vision model about oral-region visibility in the school pilot."""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import textwrap
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

from aidl_ml.datasets.manifest import ImageStore
from create_visual_audit import font
from run_dental_teachers_hibogi import sha256

BASE = "http://127.0.0.1:11434"
PILOT = ROOT / "data/annotations/toothvlm_school_pilot_v1"
MODEL = "qwen3-vl:8b-instruct"
STATUS = ("usable", "limited", "unusable", "uncertain")
ANATOMY = ("teeth", "gums", "tongue", "inner_lip_or_cheek", "palate", "throat", "other_oral")
ISSUES = ("no_oral_region", "tiny_region", "blur", "exposure", "occlusion", "illustration",
          "text_overlay", "composite", "other", "none")
SCHEMA = {"type": "object", "properties": {
    "status": {"type": "string", "enum": list(STATUS)},
    "visible_anatomy": {"type": "array", "items": {"type": "string", "enum": list(ANATOMY)}},
    "issues": {"type": "array", "items": {"type": "string", "enum": list(ISSUES)}},
    "reason": {"type": "string"}},
    "required": ["status", "visible_anatomy", "issues", "reason"], "additionalProperties": False}
PROMPT = """Inspect this image for suitability for an oral-region image review. Judge only what is visible.
Oral regions include teeth, gums, tongue, inner lips or cheeks, and palate or throat. Teeth are not required.
Use usable when at least one oral region is clearly visible and large enough for visual review.
Use limited when oral anatomy is visible but small, blurry, obscured, overexposed, or difficult to inspect.
Use unusable when no oral region is visible or image quality prevents meaningful review.
Use uncertain if you cannot tell. Flag illustrations, text overlays and composites in issues when present.
List only visible anatomy. Give a short reason. Do not diagnose disease or infer unseen teeth."""
STRICT_PROMPT = """Screen this image for a dataset of real clinical oral photographs. Judge only visible content.
Oral regions include teeth, gums, tongue, inner lips or cheeks, and palate or throat. Teeth are not required.
Mark usable only for a single real photograph with an oral region large and sharp enough for detailed review.
Mark limited if oral anatomy is visible but blur, clipping, overexposure, occlusion, text or a collage impairs review.
Mark unusable if no oral region is visible, detail is too degraded to inspect, or the image is only an illustration.
Mark uncertain if you cannot judge. Flag all visible quality issues. List only anatomy you can actually see.
Give a short reason. Do not diagnose disease or infer unseen anatomy."""

MEDIA_ISSUES = ("illustration", "render", "collage", "screenshot", "watermark", "text_overlay",
                "stretch", "blur", "exposure", "no_oral_region", "other", "none")
MEDIA_SCHEMA = {**SCHEMA, "properties": {**SCHEMA["properties"],
    "issues": {"type": "array", "items": {"type": "string", "enum": list(MEDIA_ISSUES)}}}}
MEDIA_PROMPT = """Screen this image for a dataset of single real clinical oral photographs.
Look for drawings, cartoons, 3D renders, diagrams, collages, split panels, screenshots, watermarks,
labels or arrows, and stretched images. Flag every visible problem even when a real mouth is also visible.
Use illustration for a drawing or diagram, render for a computer-generated image, collage for multiple
panels or pictures, screenshot for a visible screen or webpage, watermark for a logo or watermark,
text_overlay for added text or arrows, and stretch for obvious geometric distortion.
Oral regions include teeth, gums, tongue, inner lips or cheeks, and palate or throat. Teeth are optional.
Use usable only for one clear real oral photo without these problems. Use limited for a real oral photo
with overlays, collage, stretch, blur or poor exposure. Use unusable for only drawings or renders,
no oral region, or detail too poor to inspect. Use uncertain when you cannot judge.
List only visible anatomy and issues. Give a short reason. Do not diagnose disease."""


def request_json(endpoint, payload=None, timeout=180):
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(BASE + endpoint, data=data, headers={"Content-Type": "application/json"})
    # Keep image bytes on the local connection even when a system proxy is configured.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=timeout) as response:
        return json.load(response)


def image_payload(image):
    with image.copy() as resized:
        resized.thumbnail((896, 896), Image.Resampling.LANCZOS)
        with io.BytesIO() as buffer:
            resized.save(buffer, format="JPEG", quality=92)
            return base64.b64encode(buffer.getvalue()).decode("ascii")


def validate_result(result, schema=SCHEMA):
    if not isinstance(result, dict) or set(result) != set(schema["required"]):
        raise ValueError("Invalid Qwen response fields")
    if result["status"] not in STATUS or not isinstance(result["reason"], str):
        raise ValueError("Invalid Qwen status or reason")
    for key in ("visible_anatomy", "issues"):
        allowed = schema["properties"][key]["items"]["enum"]
        if not isinstance(result[key], list) or any(v not in allowed for v in result[key]):
            raise ValueError(f"Invalid Qwen {key}")
    return result


def classify(image, model, prompt=PROMPT, schema=SCHEMA):
    response = request_json("/api/generate", {"model": model, "prompt": prompt, "images": [image_payload(image)],
        "format": schema, "stream": False, "keep_alive": "5m",
        "options": {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 180}})
    return validate_result(json.loads(response["response"]), schema)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def select_sample(sample, numbers):
    if numbers is None:
        return sample
    if len(set(numbers)) != len(numbers) or not set(numbers) <= {r["number"] for r in sample}:
        raise ValueError("Numbers must be unique pilot sample numbers")
    return [r for r in sample if r["number"] in set(numbers)]


def run_sample(args):
    sample = read_json(args.pilot / "sample.json")
    metadata = read_json(args.output / "meta.json") if hasattr(args, "output") else {}
    return select_sample(sample, metadata.get("sample_numbers"))


def model_metadata(model):
    tags = request_json("/api/tags", timeout=10)["models"]
    match = next((m for m in tags if m["name"] == model), None)
    if match is None:
        raise ValueError(f"Local Ollama model is not installed: {model}")
    details = request_json("/api/show", {"model": model}, timeout=15)
    if "vision" not in details.get("capabilities", []):
        raise ValueError(f"Local model lacks vision capability: {model}")
    return {"name": model, "digest": match["digest"], "details": details.get("details", {})}


def run(args):
    sample = select_sample(read_json(args.pilot / "sample.json"), args.numbers)
    source = read_json(args.pilot / "meta.json")
    if sha256(args.input) != source["input_sha256"]:
        raise ValueError("Input ZIP differs from the pilot")
    if args.limit is not None and not 1 <= args.limit <= len(sample):
        raise ValueError("Limit must be within the sample size")
    prompt, schema = {"standard": (PROMPT, SCHEMA), "strict": (STRICT_PROMPT, SCHEMA),
                      "media": (MEDIA_PROMPT, MEDIA_SCHEMA)}[args.policy]
    meta = {"model": model_metadata(args.model), "input_sha256": source["input_sha256"],
            "sample_sha256": sha256(args.pilot / "sample.json"), "prompt": prompt, "schema": schema,
            "options": {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 180},
            "max_image_side": 896, "scope": "School pilot sample only"}
    if args.numbers is not None:
        meta["sample_numbers"] = [r["number"] for r in sample]
    meta_path, results = args.output / "meta.json", args.output / "results.jsonl"
    if args.resume:
        if read_json(meta_path) != meta or not results.exists():
            raise ValueError("Resume metadata does not match")
        prior = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()]
        if [r["image_id"] for r in prior] != [r["image_id"] for r in sample[:len(prior)]]:
            raise ValueError("Existing results are not a prefix of the sample")
    else:
        if args.output.exists() and any(args.output.iterdir()):
            raise ValueError("Output must be new or empty, or use --resume")
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(meta_path, meta)
        results.touch(exist_ok=False)
        prior = []
    end = args.limit or len(sample)
    with ImageStore(args.input) as store, results.open("a", encoding="utf-8") as out:
        for index, row in enumerate(sample[len(prior):end], len(prior) + 1):
            with store.image(row["relative_path"]) as image:
                start = time.perf_counter()
                prediction = classify(image, args.model, prompt, schema)
                seconds = time.perf_counter() - start
            out.write(json.dumps({"number": row["number"], "image_id": row["image_id"],
                                  "prediction": prediction, "seconds": seconds}, allow_nan=False) + "\n")
            out.flush()
            print(f"Qwen oral screening {index}/{end} {prediction['status']}", flush=True)


def report(args):
    sample = run_sample(args)
    rows = [json.loads(line) for line in (args.output / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    if [r["image_id"] for r in rows] != [r["image_id"] for r in sample]:
        raise ValueError("Screening results are incomplete")
    counts = Counter(r["prediction"]["status"] for r in rows)
    anatomy = Counter(a for r in rows for a in r["prediction"]["visible_anatomy"])
    issues = Counter(i for r in rows for i in r["prediction"]["issues"])
    groups = {}
    for source, row in zip(sample, rows, strict=True):
        groups.setdefault(source["original_label"], Counter())[row["prediction"]["status"]] += 1
    summary = {"images": len(rows), "status_counts": counts, "visible_anatomy_counts": anatomy,
               "issue_counts": issues, "by_source_label": groups,
               "note": "Model judgements require visual verification. Folder labels are not quality truth."}
    path = args.output / "summary.json"
    if path.exists():
        raise ValueError("Summary already exists")
    write_json(path, summary)
    print(json.dumps(summary, indent=2), flush=True)


def compare(args):
    first, second = (read_json(path / "meta.json") for path in (args.first, args.second))
    for key in ("input_sha256", "sample_sha256", "model", "options"):
        if first[key] != second[key]:
            raise ValueError(f"Runs differ in {key}")
    def rows(path):
        return {r["image_id"]: r["prediction"] for r in
                (json.loads(line) for line in (path / "results.jsonl").read_text(encoding="utf-8").splitlines())}
    a, b = rows(args.first), rows(args.second)
    if not a or set(a) != set(b):
        raise ValueError("Runs must cover the same images")
    transitions = Counter(f"{a[i]['status']} -> {b[i]['status']}" for i in a)
    print(json.dumps({"images": len(a), "status_transitions": transitions}, indent=2), flush=True)


def check_review(args):
    manual = read_json(args.manual)
    review = {int(n) for n in manual["review"]}
    clear = set(manual["clear_photo_examples"])
    if not review or not clear or review & clear:
        raise ValueError("Manual review needs distinct review and clear examples")
    if args.output.exists():
        raise ValueError("Comparison output already exists")
    report = {"note": "Selected subjective examples. Counts are not population accuracy.", "runs": {}}
    for run in args.run:
        name, sep, path = run.partition("=")
        if not sep or not name or name in report["runs"]:
            raise ValueError("Use unique NAME=PATH runs")
        rows = [json.loads(line) for line in (Path(path) / "results.jsonl").read_text(encoding="utf-8").splitlines()]
        predictions = {r["number"]: r["prediction"] for r in rows}
        if not (review | clear) <= set(predictions):
            raise ValueError(f"Run {name} is missing manual examples")
        report["runs"][name] = {}
        for rule in ("status", "status_or_issue"):
            def flagged(number, predictions=predictions, rule=rule):
                p = predictions[number]
                return p["status"] != "usable" or (rule == "status_or_issue" and bool(set(p["issues"]) - {"none"}))

            report["runs"][name][rule] = {"review_examples": len(review), "review_flagged": sum(map(flagged, review)),
                "review_missed_numbers": sorted(n for n in review if not flagged(n)), "clear_examples": len(clear),
                "clear_flagged_numbers": sorted(n for n in clear if flagged(n))}
    write_json(args.output, report)
    print(json.dumps(report, indent=2), flush=True)


def check_media(args):
    manual = read_json(args.manual)
    expected = {int(n): set(issues) for n, issues in manual["examples"].items()}
    clear = set(manual["clear_photo_examples"])
    media = set(MEDIA_ISSUES) - {"blur", "exposure", "no_oral_region", "other", "none"}
    if not expected or not clear or set(expected) & clear or any(not v or not v <= media for v in expected.values()):
        raise ValueError("Use distinct clear and media examples with valid media issue names")
    if args.output.exists():
        raise ValueError("Comparison output already exists")
    report = {"note": "Selected subjective examples. Counts do not estimate population accuracy.", "runs": {}}
    reference = None
    for run in args.run:
        name, sep, path = run.partition("=")
        if not sep or not name or name in report["runs"]:
            raise ValueError("Use unique NAME=PATH runs")
        folder = Path(path)
        metadata = read_json(folder / "meta.json")
        settings = {key: metadata[key] for key in ("input_sha256", "sample_sha256", "model", "options")}
        if reference is not None and settings != reference:
            raise ValueError("Runs must use the same input, sample, model and options")
        reference = settings
        rows = [json.loads(line) for line in (folder / "results.jsonl").read_text(encoding="utf-8").splitlines()]
        predictions = {r["number"]: r["prediction"] for r in rows}
        if not (set(expected) | clear) <= set(predictions):
            raise ValueError(f"Run {name} is missing manual examples")
        def flagged(n, predictions=predictions):
            return predictions[n]["status"] != "usable"

        def matched(n, predictions=predictions):
            return bool(set(predictions[n]["issues"]) & expected[n])

        report["runs"][name] = {
            "media_examples": len(expected), "status_flagged": sum(map(flagged, expected)),
            "status_missed_numbers": sorted(n for n in expected if not flagged(n)),
            "issue_matched": sum(map(matched, expected)),
            "issue_missed_numbers": sorted(n for n in expected if not matched(n)),
            "clear_examples": len(clear), "clear_status_flagged_numbers": sorted(n for n in clear if flagged(n))}
    write_json(args.output, report)
    print(json.dumps(report, indent=2), flush=True)


def controls(args):
    sample = {r["number"]: r for r in read_json(args.pilot / "sample.json")}
    source = read_json(args.pilot / "meta.json")
    if sha256(args.input) != source["input_sha256"]:
        raise ValueError("Input ZIP differs from the pilot")
    specs = []
    for spec in args.crop:
        parts = spec.split(",")
        if len(parts) != 5:
            raise ValueError("Each crop must be NUMBER,X1,Y1,X2,Y2 in normalized coordinates")
        number, box = int(parts[0]), tuple(map(float, parts[1:]))
        if number not in sample or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
            raise ValueError("Invalid sample number or crop")
        specs.append((number, box))
    if args.output.exists():
        raise ValueError("Control output already exists")
    model = model_metadata(args.model)
    results = []
    with ImageStore(args.input) as store:
        for number, box in specs:
            with store.image(sample[number]["relative_path"]) as image:
                bounds = tuple(round(v * (image.width if i % 2 == 0 else image.height)) for i, v in enumerate(box))
                with image.crop(bounds) as crop:
                    if not crop.width or not crop.height:
                        raise ValueError("Crop is empty")
                    results.append({"number": number, "normalized_crop": box,
                                    "standard": classify(crop, args.model, PROMPT),
                                    "strict": classify(crop, args.model, STRICT_PROMPT)})
    write_json(args.output, {"model": model, "input_sha256": source["input_sha256"], "controls": results,
                             "note": "Derived crops for a limited negative-control check."})
    print(f"Control results saved to {args.output}", flush=True)


def review_tile(image, source, prediction):
    colors = {"usable": "#74e29a", "limited": "#ffd166", "unusable": "#ff6868", "uncertain": "#bba8ff"}
    status = prediction["status"]
    canvas = Image.new("RGB", (400, 360), "#20252b")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 5), f"#{source['number']:03d} | {status} | {source['original_label']}",
              font=font(16), fill=colors[status])
    with ImageOps.contain(image, (388, 245), Image.Resampling.LANCZOS) as fitted:
        canvas.paste(fitted, ((400 - fitted.width) // 2, 31 + (245 - fitted.height) // 2))
    anatomy = ", ".join(prediction["visible_anatomy"]) or "none"
    issues = ", ".join(prediction["issues"]) or "none"
    lines = ["Anatomy " + anatomy, "Issues " + issues, prediction["reason"]]
    y = 278
    for text in lines:
        for line in textwrap.wrap(text, width=52)[:3]:
            if y > 344:
                break
            draw.text((8, y), line, font=font(13), fill="#d6e1ec")
            y += 14
    return canvas


def review(args):
    sample = run_sample(args)
    metadata = read_json(args.output / "meta.json")
    if (sha256(args.input) != metadata["input_sha256"] or
            sha256(args.pilot / "sample.json") != metadata["sample_sha256"]):
        raise ValueError("Input or sample differs from the Qwen run")
    rows = [json.loads(line) for line in (args.output / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    if [r["image_id"] for r in rows] != [r["image_id"] for r in sample]:
        raise ValueError("Screening results are incomplete")
    folder = args.output / "review"
    if folder.exists():
        raise ValueError("Review folder already exists")
    folder.mkdir(parents=True)
    links = []
    with ImageStore(args.input) as store:
        for start in range(0, len(sample), 12):
            with Image.new("RGB", (1600, 1080), "#101419") as sheet:
                for offset, (source, row) in enumerate(zip(sample[start:start + 12], rows[start:start + 12], strict=True)):
                    with (store.image(source["relative_path"]) as image,
                          review_tile(image, source, row["prediction"]) as tile):
                        sheet.paste(tile, ((offset % 4) * 400, (offset // 4) * 360))
                filename = f"sheet_{start // 12 + 1:02d}.png"
                sheet.save(folder / filename)
            links.append(f'<p><a href="{filename}">{filename}</a></p><img src="{filename}" alt="Qwen screening">')
    (folder / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>Qwen oral screening</title>'
        '<style>body{font:16px system-ui;background:#171c22;color:#eee;margin:2rem}img{width:100%;max-width:1600px}'
        'a{color:#8ed6ff}</style><h1>Qwen oral screening</h1><p>Model judgements require visual review.</p>'
        + "".join(links), encoding="utf-8")
    print(f"Review saved to {folder}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    execute = sub.add_parser("run")
    execute.add_argument("--model", default=MODEL)
    execute.add_argument("--policy", choices=("standard", "strict", "media"), default="standard")
    execute.add_argument("--numbers", type=int, nargs="+", help="Select pilot sample numbers for a targeted probe")
    execute.add_argument("--limit", type=int, help="Stop after this many sample images")
    execute.add_argument("--resume", action="store_true")
    summary = sub.add_parser("report")
    view = sub.add_parser("review")
    comparison = sub.add_parser("compare")
    comparison.add_argument("--first", type=Path, required=True)
    comparison.add_argument("--second", type=Path, required=True)
    audit = sub.add_parser("check-review")
    audit.add_argument("--manual", type=Path, required=True)
    audit.add_argument("--run", action="append", required=True, metavar="NAME=PATH")
    audit.add_argument("--output", type=Path, required=True)
    media = sub.add_parser("check-media")
    media.add_argument("--manual", type=Path, required=True)
    media.add_argument("--run", action="append", required=True, metavar="NAME=PATH")
    media.add_argument("--output", type=Path, required=True)
    control = sub.add_parser("controls")
    control.add_argument("--pilot", type=Path, default=PILOT)
    control.add_argument("--input", type=Path, default=ROOT / "data/dataset.zip")
    control.add_argument("--model", default=MODEL)
    control.add_argument("--output", type=Path, required=True)
    control.add_argument("--crop", action="append", required=True)
    for command in (execute, summary, view):
        command.add_argument("--pilot", type=Path, default=PILOT)
        command.add_argument("--output", type=Path, default=PILOT / "qwen_oral_screen_v1")
    execute.add_argument("--input", type=Path, default=ROOT / "data/dataset.zip")
    view.add_argument("--input", type=Path, default=ROOT / "data/dataset.zip")
    args = parser.parse_args()
    try:
        {"run": run, "report": report, "review": review, "compare": compare,
         "check-review": check_review, "check-media": check_media, "controls": controls}[args.command](args)
    except (ValueError, OSError, urllib.error.URLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
