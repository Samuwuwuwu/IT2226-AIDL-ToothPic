"""Compare local Qwen worker counts on the same dental images."""

import argparse
import hashlib
import json
import os
import subprocess
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import screen_dental_photo_families as screen
from aidl_ml.datasets.manifest import ImageStore


def sample_rows(rows, count):
    by_source = defaultdict(list)
    for row in rows:
        by_source[row["sources"][0]].append(row)
    for group in by_source.values():
        group.sort(key=lambda r: hashlib.sha256(("42:" + r["id"]).encode()).digest())
    return [group[i] for i in range(max(map(len, by_source.values())))
            for _, group in sorted(by_source.items()) if i < len(group)][:count]


def gpu_sampler(stop, samples):
    while not stop.is_set():
        try:
            result = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                    capture_output=True, text=True, timeout=5, check=True,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            samples.extend(int(n.strip()) for n in result.stdout.splitlines() if n.strip().isdigit())
        except (OSError, subprocess.SubprocessError):
            pass
        stop.wait(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:11436")
    parser.add_argument("--model", default=screen.qwen.MODEL)
    parser.add_argument("--count", type=int, default=24)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("count must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "summary.json").exists():
        raise FileExistsError("Choose a new benchmark output directory")
    screen.qwen.BASE = screen.local_endpoint(args.endpoint)
    model = screen.qwen.model_metadata(args.model)
    rows = sample_rows(screen.load_rows(screen.REGISTRY, screen.ASSIGNMENTS), args.count)
    with ExitStack() as stack:
        stores, inputs = {}, []
        for row in rows:
            ref = row["ref"]
            if ref["path"] not in stores:
                stores[ref["path"]] = stack.enter_context(ImageStore(Path(ref["path"])))
            with stores[ref["path"]].open(ref["member"]) as stream:
                raw = stream.read()
            if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                raise ValueError(f"Image hash mismatch: {row['id']}")
            inputs.append(raw)
    # Exclude model loading from the timed comparisons.
    screen.screen_bytes(inputs[0], args.model)
    baseline, results = {}, []
    for workers in (1, 4, 6):
        stop, memory = threading.Event(), []
        monitor = threading.Thread(target=gpu_sampler, args=(stop, memory), daemon=True)
        monitor.start()

        def infer(raw):
            try:
                prediction, seconds, _ = screen.screen_bytes(raw, args.model)
                return {"prediction": prediction, "seconds": seconds}
            except Exception as exc:
                return {"error": f"{type(exc).__name__}: {exc}"}

        started = time.monotonic()
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                outputs = list(pool.map(infer, inputs))
        finally:
            elapsed = time.monotonic() - started
            stop.set()
            monitor.join()
        records = [{"id": r["id"], **p} for r, p in zip(rows, outputs)]
        if workers == 1:
            baseline = {r["id"]: r["prediction"] for r in records if "prediction" in r}
        comparable = [r for r in records if "prediction" in r and r["id"] in baseline]
        status_agree = sum(r["prediction"]["status"] == baseline[r["id"]]["status"] for r in comparable)
        issues_agree = sum(set(r["prediction"]["issues"]) == set(baseline[r["id"]]["issues"])
                           for r in comparable)
        result = {"workers": workers, "images": len(rows), "successes": sum("prediction" in r for r in records),
                  "wall_seconds": round(elapsed, 3), "images_per_second": round(len(rows) / elapsed, 4),
                  "peak_gpu_used_mib": max(memory) if memory else None, "compared": len(comparable),
                  "status_agreement": status_agree, "issue_set_agreement": issues_agree}
        (args.output / f"workers_{workers}.jsonl").write_text(
            "".join(json.dumps(r, allow_nan=False) + "\n" for r in records), encoding="utf8")
        results.append(result)
        print(json.dumps(result), flush=True)
    if screen.qwen.model_metadata(args.model) != model:
        raise ValueError("Ollama model changed during benchmark")
    screen.write_json(args.output / "summary.json", {"model": model, "endpoint": screen.qwen.BASE,
                      "prompt": screen.qwen.MEDIA_PROMPT, "ids": [r["id"] for r in rows],
                      "results": results, "note": "Agreement measures consistency against one worker, not accuracy."})


if __name__ == "__main__":
    main()
