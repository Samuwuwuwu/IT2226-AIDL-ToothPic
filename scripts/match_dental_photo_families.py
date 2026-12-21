"""Find transformed photo copies across the complete local dental registry.

The registry already groups known copies. This pass searches its retained
representatives across all sources and splits and records additional links.
It never modifies the registry, images, annotations or split assignments.
"""

import argparse
import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from aidl_ml.datasets.manifest import ImageStore
from audit_dental_split_leakage import (
    FEATURES, SIZE, build_tables, describe, verify, votes_for,
)

VERSION = "registry-orb-lsh-v1"
REGISTRY = Path("data/curated/dental_registry_v1/manifest.jsonl")
ASSIGNMENTS = Path("data/splits/dental_family_v3/assignments.jsonl")


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf8")
    os.replace(temporary, path)


def load_rows(registry, assignments):
    splits = {}
    with assignments.open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            if row["image_id"] in splits:
                raise ValueError("Duplicate split ID")
            splits[row["image_id"]] = row["split"]
    rows = []
    with registry.open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            rows.append({"id": row["image_id"], "sha256": row["sha256"], "ref": row["image_ref"],
                         "split": splits.get(row["image_id"], "unknown"),
                         "sources": sorted({e["source"] for e in row["evidence"]})})
    rows.sort(key=lambda r: r["id"])
    if len({r["id"] for r in rows}) != len(rows) or set(splits) != {r["id"] for r in rows}:
        raise ValueError("Registry and split IDs disagree")
    return rows


def high_agreement(pair):
    return (pair["correlation"] >= .95 and pair["inliers"] >= 35
            and pair["inlier_fraction"] >= .5)


def components(rows, pairs):
    parent = {r["id"]: r["id"] for r in rows}

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for pair in pairs:
        if high_agreement(pair):
            a, b = root(pair["query"]), root(pair["reference"])
            if a != b:
                parent[max(a, b)] = min(a, b)
    groups = defaultdict(list)
    for row in rows:
        groups[root(row["id"])].append(row)
    return [groups[k] for k in sorted(groups)]


def open_reader(stack):
    stores = {}

    @lru_cache(maxsize=256)
    def read_gray(ref_path, member, expected):
        if ref_path not in stores:
            stores[ref_path] = stack.enter_context(ImageStore(Path(ref_path)))
        with stores[ref_path].open(member) as stream:
            raw = stream.read()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Image hash mismatch: {member}")
        image = cv2.imdecode(np.frombuffer(raw, np.uint8),
                             cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None:
            raise ValueError(f"Unreadable image: {member}")
        h, w = image.shape
        if max(h, w) > SIZE:
            image = cv2.resize(image, (max(1, round(w * SIZE / max(h, w))),
                                       max(1, round(h * SIZE / max(h, w)))), interpolation=cv2.INTER_AREA)
        return image

    def read(row):
        return read_gray(row["ref"]["path"], row["ref"]["member"], row["sha256"])

    return read


def feature_cache(rows, read, output, config):
    path, metadata = output / "features.npz", output / "features.json"
    if path.exists() and metadata.exists():
        if json.loads(metadata.read_text(encoding="utf8")) != config:
            raise ValueError("Feature cache configuration differs")
    elif path.exists() or metadata.exists():
        raise ValueError("Incomplete feature cache. Use a new output directory.")
    else:
        points, descriptors, shapes, offsets = [], [], [], [0]
        for i, row in enumerate(rows, 1):
            image = read(row)
            p, d = describe(image)
            points.append(p)
            descriptors.append(d)
            shapes.append(image.shape)
            offsets.append(offsets[-1] + len(d))
            if i % 1000 == 0:
                print(f"Features {i}/{len(rows)}", flush=True)
        with (output / "features.tmp").open("wb") as stream:
            np.savez(stream, points=np.concatenate(points), descriptors=np.concatenate(descriptors),
                     shapes=np.asarray(shapes), offsets=np.asarray(offsets))
        os.replace(output / "features.tmp", path)
        write_json(metadata, config)
    with np.load(path) as cache:
        return {key: cache[key] for key in cache.files}


def completed_prefix(path, rows):
    if not path.exists():
        return 0
    count = 0
    with path.open("rb+") as stream:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                stream.seek(start)
                stream.truncate()
                break
            result = json.loads(line)
            if count >= len(rows) or result["id"] != rows[count]["id"]:
                raise ValueError("Result stream is not a manifest prefix")
            count += 1
    return count


def scan(rows, cache, read, output, top, workers, stop_after=None):
    points, desc, offsets = cache["points"], cache["descriptors"], cache["offsets"]
    bits, tables = build_tables(cache)
    results = output / "queries.jsonl"
    first = completed_prefix(results, rows)
    end = min(len(rows), stop_after or len(rows))
    if first >= end:
        return

    def features(i):
        return points[offsets[i]:offsets[i + 1]], desc[offsets[i]:offsets[i + 1]]

    def query(i):
        cv2.setRNGSeed(42)
        image = read(rows[i])
        mirror = cv2.flip(image, 1)
        oriented = [(image, *features(i)), (mirror, *describe(mirror))]
        candidates = []
        for orientation, (_, _, descriptor) in enumerate(oriented):
            votes = votes_for(descriptor, bits, tables, len(rows))
            # Only earlier IDs are eligible so each unordered pair is checked once.
            votes[i:] = 0
            k = min(top, int((votes > 0).sum()))
            if k:
                candidates.extend((float(votes[j]), int(j), orientation)
                                  for j in np.argpartition(votes, -k)[-k:])
        found, accepted = [], set()
        for _, j, orientation in sorted(candidates, reverse=True):
            if j in accepted:
                continue
            query_image, p, d = oriented[orientation]
            # Decode the reference only if geometric verification needs it.
            proof = verify(p, d, query_image, *features(j), cache["shapes"][j], lambda: read(rows[j]))
            if proof:
                found.append({"query": rows[i]["id"], "reference": rows[j]["id"],
                              "flipped": bool(orientation), **proof})
                accepted.add(j)
        return {"id": rows[i]["id"], "pairs": found}

    started = time.monotonic()
    with results.open("a", encoding="utf8", newline="\n") as stream, ThreadPoolExecutor(workers) as pool:
        for i, result in enumerate(pool.map(query, range(first, end)), first + 1):
            stream.write(json.dumps(result, separators=(",", ":")) + "\n")
            if i % 50 == 0 or i == end:
                stream.flush()
            if i % 250 == 0 or i == end:
                print(f"Matched {i}/{len(rows)} ({time.monotonic() - started:.0f}s this run)", flush=True)


def summarize(rows, output):
    pairs = []
    with (output / "queries.jsonl").open(encoding="utf8") as stream:
        for result in map(json.loads, stream):
            pairs.extend(result["pairs"])
    groups = components(rows, pairs)
    sizes, cross_split, by_source = Counter(), 0, Counter()
    temporary = output / "families.tmp"
    with temporary.open("w", encoding="utf8", newline="\n") as stream:
        for group in groups:
            ids = sorted(r["id"] for r in group)
            family_id = "family_" + hashlib.sha256("\n".join(ids).encode()).hexdigest()[:24]
            splits = sorted({r["split"] for r in group})
            active = set(splits) & {"train", "valid", "test"}
            cross_split += len(active) > 1
            sizes[len(group)] += 1
            if len(group) > 1:
                by_source.update({s for r in group for s in r["sources"]})
            stream.write(json.dumps({"family_id": family_id, "members": ids, "old_splits": splits},
                                    separators=(",", ":")) + "\n")
    os.replace(temporary, output / "families.jsonl")
    summary = {"registry_representatives": len(rows), "families": len(groups),
               "family_size_histogram": dict(sorted(sizes.items())),
               "additional_high_agreement_pairs": sum(map(high_agreement, pairs)),
               "all_candidate_pairs": len(pairs), "families_crossing_active_splits": cross_split,
               "sources_in_multi_image_families": dict(sorted(by_source.items())),
               "rule": "correlation >= 0.95, inliers >= 35, inlier_fraction >= 0.5",
               "limitations": "Candidate links and transitive groups can contain errors. Only retained registry "
                              "representatives were searched. Different photos of a patient can remain separate."}
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--assignments", type=Path, default=ASSIGNMENTS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--stop-after", type=int, help="Stop after this many queries for a pilot")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.top < 1 or args.workers < 1 or (args.stop_after is not None and args.stop_after < 1):
        parser.error("top, workers and stop-after must be positive")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    config = {"version": VERSION, "registry_sha256": file_hash(args.registry),
              "assignments_sha256": file_hash(args.assignments), "script_sha256": file_hash(Path(__file__)),
              "audit_sha256": file_hash(Path(__file__).with_name("audit_dental_split_leakage.py")),
              "size": SIZE, "features": FEATURES, "top": args.top}
    meta = args.output / "run.json"
    if args.output.exists() and any(args.output.iterdir()):
        if not args.resume or not meta.exists() or json.loads(meta.read_text(encoding="utf8")) != config:
            raise ValueError("Existing output requires matching configuration and --resume")
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(meta, config)
    rows = load_rows(args.registry, args.assignments)
    print(f"Loaded {len(rows)} retained registry images", flush=True)
    with ExitStack() as stack:
        read = open_reader(stack)
        cache = feature_cache(rows, read, args.output, config)
        scan(rows, cache, read, args.output, args.top, args.workers, args.stop_after)
    if completed_prefix(args.output / "queries.jsonl", rows) == len(rows):
        summarize(rows, args.output)


if __name__ == "__main__":
    main()
