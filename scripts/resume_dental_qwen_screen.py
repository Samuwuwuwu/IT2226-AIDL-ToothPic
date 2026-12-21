"""Resume a binary screen, recovering truncated Qwen replies with a status-only retry."""

import argparse
import hashlib
import io
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

import screen_dental_binary as screen


ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ROOT / "data/audits/dental_photo_families_v1/families.jsonl"
STATUS_SCHEMA = {"type": "object", "properties": {"status": {"type": "string", "enum": ["pass", "fail"]}},
                 "required": ["status"], "additionalProperties": False}


def recover_next(output, config):
    if screen.file_hash(Path(screen.__file__)) != config["script_sha256"]:
        raise ValueError("Screen script changed since this run")
    if screen.qwen.model_metadata(config["model"]["name"]) != config["model"]:
        raise ValueError("Qwen model changed since this run")
    rows = screen.load_rows(screen.REGISTRY, screen.ASSIGNMENTS)
    with FAMILIES.open(encoding="utf8") as stream:
        rows = screen.ordered_images(rows, list(map(json.loads, stream)))
    rows, _ = screen.partition_sources(rows, config["exclude_sources"])
    with screen.run_lock(output):
        results = output / "results.jsonl"
        index = screen.completed_prefix(results, rows)
        if index == len(rows):
            raise ValueError("No remaining image to recover")
        row = rows[index]
        ref = row["ref"]
        with screen.ImageStore(Path(ref["path"])) as store, store.open(ref["member"]) as stream:
            raw = stream.read()
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError("Image hash mismatch")
        prompt = config["prompt"].rsplit("Give a brief visual reason.", 1)[0].strip() + "\nReturn only the status."
        options = {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 64}
        with Image.open(io.BytesIO(raw)) as image, image.convert("RGB") as rgb:
            payload = {"model": config["model"]["name"], "prompt": prompt,
                       "images": [screen.qwen.image_payload(rgb)], "format": STATUS_SCHEMA,
                       "stream": False, "keep_alive": "5m", "options": options}
        start = time.monotonic()
        for attempt in range(3):
            try:
                response = screen.qwen.request_json("/api/generate", payload)
                prediction = json.loads(response["response"])
                if set(prediction) != {"status"} or prediction["status"] not in ("pass", "fail"):
                    raise ValueError("Invalid status-only response")
                break
            except Exception as exc:
                if attempt == 2 or not (screen.qwen_transient(exc) or isinstance(exc, (ValueError, KeyError))):
                    raise
                time.sleep(2 ** attempt)
        record = {"id": row["id"], "family_id": row["family_id"], "sha256": row["sha256"],
                  "sources": row["sources"], "prediction": {"status": prediction["status"],
                  "reason": "Status-only retry after an incomplete response."}, "seconds": time.monotonic() - start,
                  "recovery": {"method": "status_only", "prompt": prompt, "schema": STATUS_SCHEMA,
                               "options": options, "utc": datetime.now(timezone.utc).isoformat()}}
        with results.open("a", encoding="utf8", newline="\n") as stream:
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
            stream.flush()
        print(f"Recovered image {index + 1}/{len(rows)} with status-only retry", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    config = json.loads((output / "run.json").read_text(encoding="utf8"))
    screen.qwen.BASE = screen.local_endpoint(config["endpoint"])
    command = [sys.executable, str(ROOT / "scripts/screen_dental_binary.py"), "--output", str(output),
               "--families", str(FAMILIES), "--endpoint", config["endpoint"], "--model", config["model"]["name"],
               "--workers", str(config["workers"]), "--resume"]
    for source in config["exclude_sources"]:
        command.extend(["--exclude-source", source])
    while True:
        result = subprocess.run(command, cwd=ROOT, stderr=subprocess.PIPE, text=True, encoding="utf8", errors="replace")
        if result.returncode == 0:
            return
        print(result.stderr, file=sys.stderr, flush=True)
        if "json.decoder.JSONDecodeError" not in result.stderr and "ValueError: Invalid Qwen response" not in result.stderr:
            raise SystemExit(result.returncode)
        recover_next(output, config)


if __name__ == "__main__":
    main()
