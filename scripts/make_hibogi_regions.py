"""Locate mouths and teeth with a pinned VLM before looking for disease."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from hibogi_spatial_models import load_teacher, predict_batch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

from aidl_ml.annotation.spatial import anatomy_regions
from aidl_ml.datasets.manifest import ImageStore

QUERIES = {"mouth": "open mouth .", "tooth": "tooth ."}
THRESHOLDS = {"dino": 0.25, "florence": 0.10}
LIMITS = {"mouth": 1, "tooth": 8}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--teacher", choices=list(THRESHOLDS), required=True)
    parser.add_argument("--reuse-dino-tooth", type=Path, help="Earlier DINO tooth-only crop file")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    manifest_path = args.benchmark / "manifest.json"
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))["images"]
    reused, reuse_sha = {}, None
    if args.reuse_dino_tooth:
        if args.teacher != "dino":
            parser.error("Only DINO tooth regions can be reused")
        meta = json.loads(args.reuse_dino_tooth.with_suffix(".meta.json").read_text(encoding="utf-8"))
        if (meta["manifest_sha256"] != manifest_sha or meta["query"] != QUERIES["tooth"]
                or meta["max_regions"] != 8 or meta["padding"] != 0.2 or meta["nms_iou"] != 0.5
                or meta["configuration"]["box_threshold"] != THRESHOLDS["dino"]):
            parser.error("Reused DINO tooth metadata does not match")
        reused = {r["image_id"]: r["regions"] for r in
                  (json.loads(line) for line in args.reuse_dino_tooth.read_text(encoding="utf-8").splitlines())}
        if set(reused) != {r["id"] for r in manifest}:
            parser.error("Reused DINO tooth regions are incomplete")
        reuse_sha = hashlib.sha256(args.reuse_dino_tooth.read_bytes()).hexdigest()
    teacher, config = load_teacher(args.teacher, box_threshold=THRESHOLDS[args.teacher])
    metadata = {"teacher": args.teacher, "configuration": config, "manifest_sha256": manifest_sha,
                "queries": QUERIES, "threshold": THRESHOLDS[args.teacher], "limits": LIMITS,
                "padding": 0.2, "nms_iou": 0.5, "reused_tooth_sha256": reuse_sha, "version": 2}
    meta_path = args.output.with_suffix(".meta.json")
    if args.output.exists() or meta_path.exists():
        if not args.resume or not args.output.exists() or not meta_path.exists():
            parser.error("Output exists or is incomplete. Use a new path or --resume")
        if json.loads(meta_path.read_text(encoding="utf-8")) != metadata:
            parser.error("Existing region metadata does not match")
        done = {json.loads(line)["image_id"] for line in args.output.read_text(encoding="utf-8").splitlines()}
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        args.output.touch(exist_ok=False)
        done = set()
    with ImageStore(args.benchmark / "images.zip") as store, args.output.open("a", encoding="utf-8") as out:
        for index, item in enumerate(manifest, 1):
            if item["id"] in done:
                continue
            with store.image(item["file_name"]) as image:
                row = {"image_id": item["id"]}
                for part, query in QUERIES.items():
                    if part == "tooth" and reused:
                        row[part] = [{"bounds": r["bounds"], "score": r["tooth_score"]} for r in reused[item["id"]]]
                    else:
                        predictions = predict_batch(teacher, args.teacher, [image], query)[0]
                        row[part] = anatomy_regions(predictions, image.size, THRESHOLDS[args.teacher], LIMITS[part])
                out.write(json.dumps(row, allow_nan=False) + "\n")
                out.flush()
            if index % 50 == 0 or index == len(manifest):
                print(f"{args.teacher} anatomy: {index}/{len(manifest)}", flush=True)


if __name__ == "__main__":
    main()
