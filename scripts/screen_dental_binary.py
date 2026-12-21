"""Run local binary Qwen media screening over retained registry images."""

import argparse
import hashlib
import io
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

from PIL import Image

import screen_school_oral_regions as qwen
from match_dental_photo_families import REGISTRY, ASSIGNMENTS, completed_prefix, file_hash, load_rows, write_json
from screen_dental_photo_families import local_endpoint, ordered_images
from run_school_teacher_pipeline import qwen_transient
from aidl_ml.annotation.teacher_run import run_lock
from aidl_ml.datasets.manifest import ImageStore

PROMPT = """Fail when non-oral content dominates, such as a face, or the image is blank.
Fail when blur, overexposure, color distortion or other damage hides oral detail.
Pass clear teeth or oral tissue, healthy or diseased, even in close-up. Clear ulcers can pass without visible teeth.
Give a brief visual reason."""
SCHEMA = {"type": "object", "properties": {"reason": {"type": "string"},
          "status": {"type": "string", "enum": ["pass", "fail"]}},
          "required": ["reason", "status"], "additionalProperties": False}


def classify(raw, model):
    with Image.open(io.BytesIO(raw)) as source, source.convert("RGB") as image:
        payload = {"model": model, "prompt": PROMPT, "images": [qwen.image_payload(image)],
                   "format": SCHEMA, "stream": False, "keep_alive": "5m",
                   "options": {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 192}}
    start = time.monotonic()
    for attempt in range(4):
        try:
            payload["options"]["num_predict"] = 192 * (2 ** attempt)
            response = qwen.request_json("/api/generate", payload)
            result = json.loads(response["response"])
            if (set(result) != {"status", "reason"} or result["status"] not in ("pass", "fail")
                    or not isinstance(result["reason"], str)):
                raise ValueError("Invalid Qwen response")
            return result, time.monotonic() - start
        except Exception as exc:
            if attempt == 3 or not (qwen_transient(exc) or isinstance(exc, (ValueError, KeyError))):
                raise
            time.sleep(2 ** attempt)


def partition_sources(rows, excluded_sources):
    known = {source for row in rows for source in row["sources"]}
    if unknown := set(excluded_sources) - known:
        raise ValueError(f"Unknown excluded sources: {sorted(unknown)}")
    kept, skipped = [], []
    for row in rows:
        matches = sorted(set(row["sources"]) & set(excluded_sources))
        if matches:
            skipped.append({"id": row["id"], "sources": row["sources"], "excluded_sources": matches})
        else:
            kept.append(row)
    return kept, skipped


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--families", type=Path, default=Path("data/audits/dental_photo_families_v1/families.jsonl"))
    p.add_argument("--endpoint", default="http://127.0.0.1:11436")
    p.add_argument("--model", default=qwen.MODEL)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int)
    p.add_argument("--exclude-source", action="append", default=[])
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if not 1 <= args.workers <= 8 or (args.limit is not None and args.limit < 1):
        p.error("Invalid worker count or limit")
    qwen.BASE = local_endpoint(args.endpoint)
    model = qwen.model_metadata(args.model)
    config = {"model": model, "endpoint": qwen.BASE, "workers": args.workers, "prompt": PROMPT, "schema": SCHEMA,
              "exclude_sources": sorted(set(args.exclude_source)),
              "options": {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 192},
              "retry_num_predict": [192, 384, 768, 1536],
              "max_image_side": 896, "registry_sha256": file_hash(REGISTRY),
              "assignments_sha256": file_hash(ASSIGNMENTS), "families_sha256": file_hash(args.families),
              "script_sha256": file_hash(Path(__file__))}
    rows = load_rows(REGISTRY, ASSIGNMENTS)
    with args.families.open(encoding="utf8") as stream:
        rows = ordered_images(rows, list(map(json.loads, stream)))
    total = len(rows)
    rows, skipped = partition_sources(rows, args.exclude_source)
    with run_lock(args.output):
        meta, results = args.output / "run.json", args.output / "results.jsonl"
        if meta.exists():
            if not args.resume or json.loads(meta.read_text(encoding="utf8")) != config:
                raise ValueError("Resume requires matching configuration")
        else:
            if results.exists():
                raise ValueError("Results exist without run metadata")
            write_json(meta, config)
        write_json(args.output / "excluded.json", skipped)
        first = completed_prefix(results, rows)
        end = min(len(rows), args.limit or len(rows))
        print(f"Binary screen {first}/{len(rows)}; source-excluded {len(skipped)}/{total}", flush=True)
        with ExitStack() as stack, results.open("a", encoding="utf8", newline="\n") as out, \
                ThreadPoolExecutor(max_workers=args.workers) as pool:
            stores = {}
            for start in range(first, end, args.workers):
                batch = rows[start:min(end, start + args.workers)]
                futures = []
                for row in batch:
                    ref = row["ref"]
                    if ref["path"] not in stores:
                        stores[ref["path"]] = stack.enter_context(ImageStore(Path(ref["path"])))
                    with stores[ref["path"]].open(ref["member"]) as stream:
                        raw = stream.read()
                    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                        raise ValueError("Image hash mismatch")
                    futures.append(pool.submit(classify, raw, args.model))
                for row, future in zip(batch, futures):
                    prediction, seconds = future.result()
                    record = {"id": row["id"], "family_id": row["family_id"], "sha256": row["sha256"],
                              "sources": row["sources"], "prediction": prediction, "seconds": seconds}
                    out.write(json.dumps(record, separators=(",", ":")) + "\n")
                    out.flush()
                if (start + len(batch)) % 60 < args.workers or start + len(batch) == end:
                    print(f"Screened {start + len(batch)}/{len(rows)}", flush=True)
        if qwen.model_metadata(args.model) != model:
            raise ValueError("Qwen model changed during screening")
        if completed_prefix(results, rows) == len(rows):
            counts, sources = Counter(), defaultdict(Counter)
            with results.open(encoding="utf8") as stream:
                for r in map(json.loads, stream):
                    status = r["prediction"]["status"]
                    counts[status] += 1
                    for source in r["sources"]:
                        sources[source][status] += 1
            write_json(args.output / "summary.json", {"images": len(rows), "registry_images": total,
                       "source_excluded": len(skipped), "status": dict(counts),
                       "by_source": {s: dict(c) for s, c in sources.items()},
                       "note": "Model judgments are provisional. Source counts overlap. No images were deleted."})


if __name__ == "__main__":
    main()
