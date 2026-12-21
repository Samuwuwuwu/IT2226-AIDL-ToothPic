"""Run the existing ORB photo matcher over the merged experimental view."""

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import cv2

from audit_dental_filter_bands import ROOT
from audit_dental_pixel_quality import jsonl, write_json
from audit_dental_split_leakage import FEATURES, SIZE
from match_dental_photo_families import (
    components, feature_cache, file_hash, high_agreement, open_reader, scan,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=Path("data/audits/dental_merged_photo_links_v1"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--top", type=int, default=15)
    args = parser.parse_args()
    if min(args.workers, args.top) < 1:
        parser.error("workers and top must be positive")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    quality = args.root / "quality.jsonl"
    rows = sorted(({"id": r["image_id"], "sha256": r["sha256"], "ref": r["image_ref"],
                    "split": r["split"], "sources": [r["primary_source"]]} for r in jsonl(quality)),
                  key=lambda r: r["id"])
    config = {"quality_sha256": file_hash(quality), "script_sha256": file_hash(Path(__file__)),
              "matcher_sha256": file_hash(Path(__file__).with_name("match_dental_photo_families.py")),
              "features": FEATURES, "size": SIZE, "top": args.top}
    args.output.mkdir(parents=True, exist_ok=True)
    run = args.output / "run.json"
    if run.exists() and json.loads(run.read_text(encoding="utf8")) != config:
        raise ValueError("Existing audit has different inputs")
    if not run.exists():
        write_json(run, config)
    with ExitStack() as stack:
        read = open_reader(stack)
        cache = feature_cache(rows, read, args.output, config)
        scan(rows, cache, read, args.output, args.top, args.workers)
    pairs = [p for r in jsonl(args.output / "queries.jsonl") for p in r["pairs"] if high_agreement(p)]
    split = {r["id"]: r["split"] for r in rows}
    groups = components(rows, pairs)
    crossing = [g for g in groups if len({r["split"] for r in g}) > 1]
    report = {"images": len(rows), "high_agreement_pairs": len(pairs), "photo_components": len(groups),
              "cross_split_pairs": sum(split[p["query"]] != split[p["reference"]] for p in pairs),
              "cross_split_components": len(crossing), "images_in_cross_split_components": sum(map(len, crossing)),
              "split_combinations": dict(Counter("/".join(sorted({r["split"] for r in g})) for g in crossing)),
              "note": "Candidate photo matches are heuristic. The input split is unchanged."}
    write_json(args.output / "summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
