"""Identify caries on VLM-selected oral crops and overlapping tiles."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

from hibogi_spatial_models import load_teacher, predict_batch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml/src"))

from aidl_ml.annotation.spatial import region_halves, source_box, tiles
from aidl_ml.datasets.manifest import ImageStore

QUERIES = {"visual": "a dark or brown area on a tooth .", "caries": "dental caries .",
           "spot": "a dark brown spot on a tooth .", "hole": "a dark hole in a tooth .",
           "chalk": "a white chalky spot on a tooth ."}
VARIANTS = {**{f"{part}_{proposer}_{query}": query for part in ("mouth", "tooth")
              for proposer in ("dino", "florence") for query in ("visual", "caries")},
            "tiles_visual": "visual", "tiles_caries": "caries", "halves_dino_visual": "visual",
            "halves_dino_caries": "caries", "spot": "spot", "hole": "hole", "chalk": "chalk"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def crop_bounds(variant, size, image_id, regions):
    if variant.startswith("tiles_"):
        return tiles(size)
    if variant.startswith("halves_dino_"):
        return [b for r in regions["dino"][image_id]["mouth"] for b in region_halves(tuple(r["bounds"]))]
    if variant.startswith(("mouth_", "tooth_")):
        part, proposer, _ = variant.split("_")
        return [tuple(r["bounds"]) for r in regions[proposer][image_id][part]]
    return [(0, 0, *size)]


def infer_variants(teacher, name, image, image_id, variants, regions, batch_size, grouped):
    """Batch equal prompts together when requested, then restore each crop's source coordinates."""
    results, jobs = {}, defaultdict(list)
    for variant in variants:
        bounds = crop_bounds(variant, image.size, image_id, regions)
        results[variant] = {"image_id": image_id, "variant": variant, "predictions": [],
                            "crops": len(bounds), "seconds": 0.0}
        key = QUERIES[VARIANTS[variant]] if grouped else variant
        jobs[key].extend((variant, index, bound) for index, bound in enumerate(bounds))

    def predict_jobs(batch, query):
        try:
            with ExitStack() as stack:
                crops = [stack.enter_context(image.crop(bound)) for _, _, bound in batch]
                return predict_batch(teacher, name, crops, query)
        except teacher.torch.cuda.OutOfMemoryError:
            if len(batch) == 1:
                raise
        teacher.torch.cuda.empty_cache()
        middle = len(batch) // 2
        return predict_jobs(batch[:middle], query) + predict_jobs(batch[middle:], query)

    for entries in jobs.values():
        if not entries:
            continue
        query = QUERIES[VARIANTS[entries[0][0]]]
        for offset in range(0, len(entries), batch_size):
            batch = entries[offset:offset + batch_size]
            teacher.synchronize()
            start = time.perf_counter()
            predictions = predict_jobs(batch, query)
            teacher.synchronize()
            seconds = (time.perf_counter() - start) / len(batch)
            for (variant, index, bound), candidates in zip(batch, predictions, strict=True):
                results[variant]["seconds"] += seconds
                for p in candidates:
                    if (box := source_box(p["box"], bound)) is not None:
                        results[variant]["predictions"].append({**p, "box": box, "crop_index": index})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--dino-regions", type=Path, required=True)
    parser.add_argument("--florence-regions", type=Path, required=True)
    parser.add_argument("--teacher", choices=["dino", "florence"], required=True)
    parser.add_argument("--scope", choices=["pilot", "remainder"], required=True)
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--reuse-pilot", type=Path, help="Earlier DINO pilot with matching tiles and tooth crops")
    parser.add_argument("--reuse-prefix", type=Path, help="Reuse completed rows of a compatible anatomy run")
    parser.add_argument("--group-queries", action="store_true", help="Batch equal queries across crop treatments")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or len(set(args.variants)) != len(args.variants) or (args.reuse_pilot and args.reuse_prefix):
        parser.error("Use a positive batch size and unique variants")
    manifest_path = args.benchmark / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))["images"]
    selected = [r for r in manifest if r["pilot"] == (args.scope == "pilot")]
    regions = {}
    region_hashes = {}
    for name, path in (("dino", args.dino_regions), ("florence", args.florence_regions)):
        meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        if meta["teacher"] != name or meta["manifest_sha256"] != sha(manifest_path):
            parser.error(f"{name} region metadata does not match")
        regions[name] = {r["image_id"]: r for r in lines(path)}
        if set(regions[name]) != {r["id"] for r in manifest}:
            parser.error(f"{name} regions are incomplete")
        region_hashes[name] = sha(path)
    reused = {}
    reuse_sha = None
    if args.reuse_pilot:
        meta = json.loads(args.reuse_pilot.with_suffix(".meta.json").read_text(encoding="utf-8"))
        dino_meta = json.loads(args.dino_regions.with_suffix(".meta.json").read_text(encoding="utf-8"))
        if (args.teacher != "dino" or args.scope != "pilot" or meta["teacher"] != "dino" or meta["scope"] != "pilot"
                or meta["limit"] is not None or meta["batch_size"] != args.batch_size
                or meta["manifest_sha256"] != sha(manifest_path)):
            parser.error("Earlier pilot metadata does not match")
        mapping = {"tiles": "tiles_visual", "spot": "spot", "hole": "hole", "chalk": "chalk"}
        if meta["regions_sha256"] == dino_meta["reused_tooth_sha256"]:
            mapping["teeth"] = "tooth_dino_visual"
        for old, new in mapping.items():
            expected = QUERIES[VARIANTS[new]]
            if meta["variants"].get(old) != expected:
                parser.error(f"Earlier {old} query does not match")
        reused = {(r["image_id"], mapping[r["variant"]]): r for r in lines(args.reuse_pilot)
                  if r["variant"] in mapping}
        reuse_sha = sha(args.reuse_pilot)
    if args.reuse_prefix:
        meta = json.loads(args.reuse_prefix.with_suffix(".meta.json").read_text(encoding="utf-8"))
        if (meta["teacher"] != args.teacher or meta["scope"] != args.scope
                or meta["manifest_sha256"] != sha(manifest_path) or meta["region_sha256"] != region_hashes
                or meta["variants"] != {v: QUERIES[VARIANTS[v]] for v in args.variants}):
            parser.error("Earlier anatomy run does not match")
        reused = {(r["image_id"], r["variant"]): r for r in lines(args.reuse_prefix)}
        reuse_sha = sha(args.reuse_prefix)
    teacher, config = load_teacher(args.teacher)
    if args.reuse_pilot:
        keys = ("model_id", "revision", "precision", "box_threshold", "text_threshold")
        if any(meta["configuration"].get(key) != config.get(key) for key in keys):
            parser.error("Earlier pilot model configuration does not match")
    if args.reuse_prefix:
        keys = ("model_id", "revision", "precision", "box_threshold", "text_threshold")
        if any(meta["configuration"].get(key) != config.get(key) for key in keys):
            parser.error("Earlier run model configuration does not match")
    meta = {"teacher": args.teacher, "configuration": config, "scope": args.scope,
            "variants": {v: QUERIES[VARIANTS[v]] for v in args.variants}, "batch_size": args.batch_size,
            "manifest_sha256": sha(manifest_path), "region_sha256": region_hashes,
            "reused_pilot_sha256": reuse_sha, "version": 2}
    if args.group_queries:
        meta["group_queries"] = True
    meta_path = args.output.with_suffix(".meta.json")
    if args.output.exists() or meta_path.exists():
        if not args.resume or not args.output.exists() or not meta_path.exists():
            parser.error("Output exists or is incomplete. Use a new path or --resume")
        if json.loads(meta_path.read_text(encoding="utf-8")) != meta:
            parser.error("Existing run metadata does not match")
        done = {(r["image_id"], r["variant"]) for r in lines(args.output)}
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        args.output.touch(exist_ok=False)
        done = set()
    with ImageStore(args.benchmark / "images.zip") as store, args.output.open("a", encoding="utf-8") as out:
        for index, item in enumerate(selected, 1):
            with store.image(item["file_name"]) as image:
                pending = [v for v in args.variants if (item["id"], v) not in done and (item["id"], v) not in reused]
                inferred = infer_variants(teacher, args.teacher, image, item["id"], pending, regions,
                                          args.batch_size, args.group_queries)
                for variant in args.variants:
                    key = item["id"], variant
                    if key in done:
                        continue
                    if key in reused:
                        row = {**reused[key], "variant": variant, "reused": True}
                    else:
                        row = inferred[variant]
                    out.write(json.dumps(row, allow_nan=False) + "\n")
                    out.flush()
            if index % 10 == 0 or index == len(selected):
                print(f"{args.teacher} {args.scope}: {index}/{len(selected)}", flush=True)


if __name__ == "__main__":
    main()
