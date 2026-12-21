"""Select one directly linked representative and screen obvious media failures."""

import argparse
import hashlib
import io
import json
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

from PIL import Image

import screen_school_oral_regions as qwen
from match_dental_photo_families import REGISTRY, file_hash, high_agreement, write_json
from screen_dental_photo_families import local_endpoint
from run_school_teacher_pipeline import qwen_transient
from aidl_ml.annotation.teacher_run import run_lock
from aidl_ml.datasets.manifest import ImageStore
from aidl_ml.detection import CLASSES

PROBLEM = ("none", "face_or_mouth_too_small", "no_oral_region", "severe_blur_or_exposure",
           "drawing_or_render", "composite", "uncertain")
VISIBILITY = ("yes", "no", "uncertain")
SCHEMA = {"type": "object", "properties": {
    "problem": {"type": "string", "enum": list(PROBLEM)},
    "teeth_visible": {"type": "string", "enum": list(VISIBILITY)},
    "oral_tissue_visible": {"type": "string", "enum": list(VISIBILITY)},
    "certainty": {"type": "string", "enum": ["clear", "uncertain"]},
    "reason": {"type": "string"}}, "required": ["problem", "teeth_visible", "oral_tissue_visible", "certainty", "reason"],
    "additionalProperties": False}
PROMPT = """Look at the actual photo. Screen only for obvious failures in a dental photo dataset.
Choose none for a real photo with a sufficiently large, visible oral region, even if slightly blurry,
rotated, or watermarked. Choose face_or_mouth_too_small when the face dominates and the mouth is too
small to inspect. Choose no_oral_region when no mouth or oral tissue is visible. Choose
severe_blur_or_exposure only when detail is lost, drawing_or_render for clear illustrations or 3D
renders, composite for multiple separate pictures. Choose uncertain if unclear. Teeth may be absent
in a useful tongue, gum, lip or cheek photo. Report teeth_visible yes only when tooth surfaces or
adjacent teeth around a gap can be inspected. Report oral_tissue_visible yes when gums, tongue,
inner lips, cheeks or palate can be inspected. Mark certainty clear only when confident in the
visible evidence. Give a short reason. Do not diagnose a condition."""
HARD = set(PROBLEM) - {"none", "uncertain"}
TOOTH_CLASSES = {"caries", "calculus", "hypodontia", "tooth_discoloration", "plaque"}


def decision(prediction, classes):
    if prediction["certainty"] != "clear":
        return "keep_uncertain"
    if prediction["problem"] in HARD:
        return "exclude_" + prediction["problem"]
    if (classes and set(classes) <= TOOTH_CLASSES and prediction["teeth_visible"] == "no"):
        return "exclude_no_teeth_for_tooth_classes"
    return "keep"


def representatives(registry, queries):
    rows, neighbors = {}, defaultdict(set)
    with registry.open(encoding="utf8") as stream:
        for r in map(json.loads, stream):
            classes = sorted({a["target"] for a in r["annotations"] if a["target"] in CLASSES and a["kind"] != "pseudo"})
            rows[r["image_id"]] = {"id": r["image_id"], "ref": r["image_ref"], "sha256": r["sha256"],
                                    "source": r["source"], "name": r["name"], "classes": classes}
    with queries.open(encoding="utf8") as stream:
        for r in map(json.loads, stream):
            for pair in r["pairs"]:
                if high_agreement(pair):
                    a, b = pair["query"], pair["reference"]
                    neighbors[a].add(b)
                    neighbors[b].add(a)
    def explicit_augmentation(i):
        return bool(re.search(r"(?:^|[_\- ])(?:aug(?:mented)?|rot(?:ated)?|flip(?:ped)?)(?:[_\- .]|$)",
                              rows[i]["name"].lower()))

    def rank(i):
        r = rows[i]
        return (explicit_augmentation(i), r["source"].startswith("focused_"),
                not bool(r["classes"]), -len(neighbors[i]), i)
    remaining, groups, excluded = set(rows), [], []
    # Every member must have a direct high-agreement link to its representative.
    # This prevents chains from silently absorbing unrelated photos.
    for anchor in sorted(rows, key=rank):
        if anchor not in remaining:
            continue
        members = sorted({anchor} | (neighbors[anchor] & remaining))
        remaining.difference_update(members)
        if explicit_augmentation(anchor):
            excluded.extend(members)
            continue
        r = rows[anchor]
        groups.append({**r, "family_id": "family_" + hashlib.sha256("\n".join(members).encode()).hexdigest()[:24],
                       "members": members, "original_status": "best_available_unverified"})
    return sorted(groups, key=lambda r: r["family_id"]), sorted(excluded)


def classify(raw, model):
    with Image.open(io.BytesIO(raw)) as source, source.convert("RGB") as image:
        payload = {"model": model, "prompt": PROMPT, "images": [qwen.image_payload(image)],
                   "format": SCHEMA, "stream": False, "keep_alive": "5m",
                   "options": {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 256}}
    for attempt in range(4):
        try:
            response = qwen.request_json("/api/generate", payload)
            value = json.loads(response["response"])
            if (set(value) != set(SCHEMA["required"]) or value["problem"] not in PROBLEM
                    or value["teeth_visible"] not in VISIBILITY or value["oral_tissue_visible"] not in VISIBILITY
                    or value["certainty"] not in ("clear", "uncertain") or not isinstance(value["reason"], str)):
                raise ValueError("Invalid screening response")
            return value
        except Exception as exc:
            if attempt == 3 or not (qwen_transient(exc) or isinstance(exc, (ValueError, KeyError))):
                raise
            time.sleep(2 ** attempt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--queries", type=Path, default=Path("data/audits/dental_photo_families_v1/queries.jsonl"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--endpoint", default="http://127.0.0.1:11436")
    p.add_argument("--model", default=qwen.MODEL)
    p.add_argument("--limit", type=int)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if not 1 <= args.workers <= 8 or (args.limit is not None and args.limit < 1):
        p.error("Invalid workers or limit")
    groups, excluded = representatives(REGISTRY, args.queries)
    args.output.mkdir(parents=True, exist_ok=True)
    selection = "".join(json.dumps(g, separators=(",", ":")) + "\n" for g in groups)
    selection_path = args.output / "representatives.jsonl"
    if selection_path.exists() and selection_path.read_text(encoding="utf8") != selection:
        raise ValueError("Existing representative selection differs")
    selection_path.write_text(selection, encoding="utf8")
    write_json(args.output / "selection_summary.json", {"representatives": len(groups),
        "explicit_augmented_only_excluded": len(excluded),
        "other_members_not_screened": sum(len(g["members"]) - 1 for g in groups),
        "excluded_ids": excluded, "note": "Known filename augmentations are excluded. Other originals are "
        "best available candidates because source metadata cannot prove an image is unaugmented."})
    if args.prepare_only:
        print(f"Prepared {len(groups)} representatives; {len(excluded)} explicitly augmented images excluded.")
        return
    qwen.BASE = local_endpoint(args.endpoint)
    model = qwen.model_metadata(args.model)
    config = {"model": model, "endpoint": qwen.BASE, "workers": args.workers, "prompt": PROMPT, "schema": SCHEMA,
              "registry_sha256": file_hash(REGISTRY), "queries_sha256": file_hash(args.queries),
              "script_sha256": file_hash(Path(__file__)), "policy": "obvious-only-direct-anchor-v1"}
    with run_lock(args.output):
        meta, results = args.output / "run.json", args.output / "decisions.jsonl"
        if meta.exists():
            if not args.resume or json.loads(meta.read_text(encoding="utf8")) != config:
                raise ValueError("Resume configuration differs")
        else:
            if results.exists():
                raise ValueError("Missing run metadata")
            write_json(meta, config)
        prior = []
        if results.exists():
            with results.open("rb+") as stream:
                while True:
                    pos, line = stream.tell(), stream.readline()
                    if not line:
                        break
                    if not line.endswith(b"\n"):
                        stream.seek(pos)
                        stream.truncate()
                        break
                    row = json.loads(line)
                    if len(prior) >= len(groups) or row["family_id"] != groups[len(prior)]["family_id"]:
                        raise ValueError("Results do not match family order")
                    prior.append(row)
        end = min(len(groups), args.limit or len(groups))
        print(f"Screening {len(groups)} candidate families, resuming at {len(prior)}", flush=True)
        with ExitStack() as stack, results.open("a", encoding="utf8", newline="\n") as out, \
                ThreadPoolExecutor(max_workers=args.workers) as pool:
            stores = {}
            for start in range(len(prior), end, args.workers):
                batch = groups[start:min(end, start + args.workers)]
                futures = []
                for g in batch:
                    ref = g["ref"]
                    if ref["path"] not in stores:
                        stores[ref["path"]] = stack.enter_context(ImageStore(Path(ref["path"])))
                    with stores[ref["path"]].open(ref["member"]) as stream:
                        raw = stream.read()
                    if hashlib.sha256(raw).hexdigest() != g["sha256"]:
                        raise ValueError("Image hash mismatch")
                    futures.append(pool.submit(classify, raw, args.model))
                for g, future in zip(batch, futures):
                    prediction = future.result()
                    row = {k: g[k] for k in ("family_id", "id", "members", "source", "classes")}
                    row.update(prediction=prediction, decision=decision(prediction, g["classes"]))
                    out.write(json.dumps(row, separators=(",", ":")) + "\n")
                    out.flush()
                    prior.append(row)
                if len(prior) % 60 < args.workers or len(prior) == end:
                    print(f"Screened {len(prior)}/{len(groups)}", flush=True)
        if len(prior) == len(groups):
            counts = Counter(r["decision"] for r in prior)
            write_json(args.output / "summary.json", {"families": len(groups), "decisions": dict(counts),
                "note": "Candidate families use direct links. Decisions apply to representatives only. Originals remain intact."})
            write_json(args.output / "eligible_representatives.json", [r["id"] for r in prior
                if r["decision"] in ("keep", "keep_uncertain")])
            print(dict(counts), flush=True)


if __name__ == "__main__":
    main()
