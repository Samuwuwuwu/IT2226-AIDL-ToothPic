"""Screen retained registry images with local Qwen and summarize by photo family.

Each retained image gets its own judgment. Transformed copies do not inherit a
quality judgment. Source annotations and split assignments remain unchanged.
"""

import argparse
import hashlib
import io
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image

import screen_school_oral_regions as qwen
from run_school_teacher_resilient import classify_with_recovery
from run_school_teacher_pipeline import qwen_transient
from match_dental_photo_families import (
    ASSIGNMENTS, REGISTRY, completed_prefix, file_hash, load_rows, write_json,
)
from aidl_ml.annotation.teacher_run import run_lock
from aidl_ml.datasets.manifest import ImageStore

BLOCKED = set(qwen.MEDIA_ISSUES) - {"none"}


def eligible(result):
    return result["status"] == "usable" and not (set(result["issues"]) & BLOCKED)


def ordered_images(rows, families):
    by_id = {r["id"]: r for r in rows}
    seen, ordered = set(), []
    for group in sorted(families, key=lambda g: g["family_id"]):
        for ident in sorted(group["members"]):
            if ident not in by_id or ident in seen:
                raise ValueError("Invalid or repeated family member")
            seen.add(ident)
            ordered.append({**by_id[ident], "family_id": group["family_id"]})
    if seen != set(by_id):
        raise ValueError("Families do not cover the registry")
    return ordered


def classify_retry(image, model):
    for attempt in range(4):
        try:
            return classify_with_recovery(qwen, image, model)
        except Exception as exc:
            if not qwen_transient(exc) or attempt == 3:
                raise
            time.sleep(2 ** attempt)


def local_endpoint(value):
    url = urlsplit(value)
    if (url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost", "::1")
            or not url.port or url.username or url.password or url.path or url.query or url.fragment):
        raise ValueError("Qwen endpoint must be a local HTTP address with a port")
    return value


def screen_bytes(raw, model):
    with Image.open(io.BytesIO(raw)) as source, source.convert("RGB") as image:
        start = time.monotonic()
        prediction = classify_retry(image, model)
        seconds = time.monotonic() - start
        return prediction, seconds, image.size


def report(results, output):
    status, sources = Counter(), defaultdict(Counter)
    families = defaultdict(list)
    with results.open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            prediction = row["prediction"]
            status[prediction["status"]] += 1
            for source in row["sources"]:
                sources[source][prediction["status"]] += 1
            families[row["family_id"]].append(row)
    family_status = Counter()
    decisions = []
    for family_id, members in sorted(families.items()):
        good = [r for r in members if eligible(r["prediction"])]
        counts = Counter(r["prediction"]["status"] for r in members)
        family_status["has_usable" if good else "no_usable"] += 1
        # Choose only among individually screened, eligible images. Prefer detail
        # and use the ID for deterministic ties. Labels never affect screening.
        best = max(good, key=lambda r: (r["width"] * r["height"], r["id"])) if good else None
        decisions.append({"family_id": family_id, "members": [r["id"] for r in members],
                          "status_counts": dict(counts), "eligible_ids": [r["id"] for r in good],
                          "recommended_id": best["id"] if best else None})
    temporary = output / "family_screening.tmp"
    with temporary.open("w", encoding="utf8", newline="\n") as stream:
        for decision in decisions:
            stream.write(json.dumps(decision, separators=(",", ":")) + "\n")
    temporary.replace(output / "family_screening.jsonl")
    summary = {"images": sum(status.values()), "status_counts": dict(status),
               "families": len(families), "family_status": dict(family_status),
               "by_source": {s: dict(c) for s, c in sorted(sources.items())},
               "note": "Qwen judgments are heuristic. Source counts overlap. No files or labels were removed."}
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", type=Path, required=True)
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--assignments", type=Path, default=ASSIGNMENTS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=qwen.MODEL)
    parser.add_argument("--endpoint", default=qwen.BASE)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Stop after this many images for a pilot")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    if not 1 <= args.workers <= 8:
        parser.error("workers must be between 1 and 8")
    qwen.BASE = local_endpoint(args.endpoint)
    model = qwen.model_metadata(args.model)
    config = {"model": model, "endpoint": qwen.BASE, "prompt": qwen.MEDIA_PROMPT,
              "schema": qwen.MEDIA_SCHEMA, "max_image_side": 896, "jpeg_quality": 92,
              "workers": args.workers,
              "token_budgets": [180, 512, 768], "temperature": 0, "seed": 42,
              "registry_sha256": file_hash(args.registry), "assignments_sha256": file_hash(args.assignments),
              "families_sha256": file_hash(args.families), "script_sha256": file_hash(Path(__file__)),
              "qwen_adapter_sha256": file_hash(Path(qwen.__file__)),
              "recovery_sha256": file_hash(Path(__file__).with_name("run_school_teacher_resilient.py"))}
    rows = load_rows(args.registry, args.assignments)
    with args.families.open(encoding="utf8") as stream:
        rows = ordered_images(rows, list(map(json.loads, stream)))
    with run_lock(args.output):
        meta, results = args.output / "run.json", args.output / "qwen.jsonl"
        if meta.exists():
            if not args.resume or json.loads(meta.read_text(encoding="utf8")) != config:
                raise ValueError("Existing run requires matching configuration and --resume")
        else:
            if results.exists():
                raise ValueError("Result stream exists without configuration")
            write_json(meta, config)
        first = completed_prefix(results, rows)
        end = min(len(rows), args.limit or len(rows))
        with ExitStack() as stack, results.open("a", encoding="utf8", newline="\n") as stream, \
                ThreadPoolExecutor(max_workers=args.workers) as pool:
            stores = {}
            for offset in range(first, end, args.workers):
                batch = rows[offset:min(offset + args.workers, end)]
                futures = []
                for row in batch:
                    ref = row["ref"]
                    if ref["path"] not in stores:
                        stores[ref["path"]] = stack.enter_context(ImageStore(Path(ref["path"])))
                    with stores[ref["path"]].open(ref["member"]) as handle:
                        raw = handle.read()
                    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                        raise ValueError(f"Image hash mismatch: {row['id']}")
                    futures.append(pool.submit(screen_bytes, raw, args.model))
                # Commit in manifest order so an interruption can resume safely.
                for index, (row, future) in enumerate(zip(batch, futures), offset + 1):
                    prediction, seconds, (width, height) = future.result()
                    result = {"id": row["id"], "family_id": row["family_id"], "sha256": row["sha256"],
                              "sources": row["sources"], "width": width, "height": height,
                              "prediction": prediction, "eligible": eligible(prediction), "seconds": seconds}
                    stream.write(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
                    stream.flush()
                    if index % 25 == 0 or index == end:
                        print(f"Screened {index}/{len(rows)}", flush=True)
        if qwen.model_metadata(args.model) != model:
            raise ValueError("Local model changed during screening")
        if completed_prefix(results, rows) == len(rows):
            report(results, args.output)


if __name__ == "__main__":
    main()
