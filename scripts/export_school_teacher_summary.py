"""Export shareable aggregate results without images, paths or per-image logs."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    def read(name):
        return json.loads((args.run / name).read_text(encoding="utf-8"))

    summary = read("final/summary.json")
    run = read("run.json")
    tooth = read("toothvlm.config.json")
    qwen = read("qwen.config.json")
    provenance = {
        "scope": run["scope"], "input_sha256": run["input_sha256"],
        "manifest_sha256": run["manifest_sha256"], "pseudo_policy": run["pseudo_policy"],
        "toothvlm": {k: tooth[k] for k in ("model", "checkpoint_sha256", "toothvlm_source_sha256",
                    "dinov3_source_sha256", "size", "raw_score_floor", "device", "seed", "classes", "packages")},
        "qwen": {k: qwen[k] for k in ("model", "prompt", "schema", "options", "max_image_side",
                                     "jpeg_quality", "format_retry_token_budgets", "truncated_reason_policy")
                 if k in qwen},
        "artifact_sha256": {},
    }
    for name in ("toothvlm.jsonl", "qwen.jsonl", "consistency.jsonl", "final/joined.jsonl",
                 "final/pseudo_labels.jsonl", "final/summary.json"):
        h = hashlib.sha256()
        with (args.run / name).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                h.update(chunk)
        provenance["artifact_sha256"][name] = h.hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, value in (("summary.json", summary), ("provenance.json", provenance)):
        (args.output / name).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                                       encoding="utf-8")


if __name__ == "__main__":
    main()
