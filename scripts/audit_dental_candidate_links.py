"""Link the new exports to the existing candidate photo graph without copying images."""

import argparse
import hashlib
import json
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from audit_dental_split_leakage import build_tables, describe, votes_for
from audit_roboflow_candidates import gray, strong, top_indices, verify_alignment
from dental_dataset_inputs import (CROSS_AUDIT, MATCHES, NEW_SOURCES, REGISTRY,
                                   candidate_archive, candidate_matches)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def input_paths(rows):
    return sorted({REGISTRY, MATCHES, *(candidate_archive(r["source"]) for r in rows),
                   *(s["audit"] / name for s in NEW_SOURCES.values()
                     for name in ("matches.jsonl", "run_config.json"))})


def build(output, workers):
    if output.exists():
        raise FileExistsError(f"Remove or move the existing audit before rebuilding: {output}")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    rows = candidate_matches()
    ranges = {}
    for i, row in enumerate(rows):
        source = row["source"]
        start, end = ranges.get(source, (i, i))
        if end != i:
            raise ValueError(f"Candidate source is not contiguous: {source}")
        ranges[source] = (start, i + 1)
    hashes = {p.as_posix(): digest(p) for p in input_paths(rows)}
    with ExitStack() as stack:
        archives = {s: stack.enter_context(zipfile.ZipFile(candidate_archive(s))) for s in ranges}

        @lru_cache(maxsize=256)
        def image(i):
            row = rows[i]
            return gray(archives[row["source"]].read(row["member"]))

        points, descriptors, shapes, offsets = [], [], [], [0]
        for i, row in enumerate(rows):
            raw = archives[row["source"]].read(row["member"])
            if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                raise ValueError(f"Candidate image changed: {row['member']}")
            im = gray(raw)
            p, d = describe(im)
            points.append(p)
            descriptors.append(d)
            shapes.append(im.shape)
            offsets.append(offsets[-1] + len(d))
            if (i + 1) % 5000 == 0:
                print(f"Indexed {i + 1}/{len(rows)} candidates", flush=True)
        cache = {"points": np.concatenate(points), "descriptors": np.concatenate(descriptors),
                 "shapes": np.asarray(shapes), "offsets": np.asarray(offsets)}
        del points, descriptors
        bits, tables = build_tables(cache)
        print("Candidate retrieval index ready", flush=True)
        exact = defaultdict(list)
        for i, row in enumerate(rows):
            exact[row["sha256"]].append(i)

        def features(i):
            a, b = cache["offsets"][i:i + 2]
            return cache["points"][a:b], cache["descriptors"][a:b]

        def link(i, j, proof):
            return {"source": rows[i]["source"], "member": rows[i]["member"],
                    "reference_source": rows[j]["source"], "reference_member": rows[j]["member"],
                    **proof}

        def query(i):
            cv2.setRNGSeed(42)
            source = rows[i]["source"]
            found, matched = [], set()
            for j in exact[rows[i]["sha256"]]:
                ref = rows[j]["source"]
                if j < i and ref != source and ref not in matched:
                    found.append(link(i, j, {"method": "sha256", "transform": np.eye(3).tolist()}))
                    matched.add(ref)
            original = image(i)
            flipped = cv2.flip(original, 1)
            oriented = [(original, *features(i)), (flipped, *describe(flipped))]
            rankings = defaultdict(list)
            for flip, (_, _, desc) in enumerate(oriented):
                votes = votes_for(desc, bits, tables, len(rows))
                for ref, (start, end) in ranges.items():
                    if ref == source or ref in matched or start >= i:
                        continue
                    for j in top_indices(votes, start, min(end, i), 4):
                        rankings[ref].append((float(votes[j]), j, flip))
            for ref in sorted(rankings):
                checked = set()
                for _, j, flip in sorted(rankings[ref], reverse=True):
                    if (j, flip) in checked:
                        continue
                    checked.add((j, flip))
                    im, p, d = oriented[flip]
                    proof = verify_alignment(p, d, im, *features(j), tuple(cache["shapes"][j]),
                                             lambda j=j: image(j), bool(flip))
                    if strong(proof):
                        found.append(link(i, j, {"method": "orb", **proof}))
                        break
            return found

        # Within-source links are already present in each saved audit.
        queries = [i for i, row in enumerate(rows) if row["source"] in NEW_SOURCES]
        links = []
        with ThreadPoolExecutor(workers) as pool:
            for count, result in enumerate(pool.map(query, queries), 1):
                links.extend(result)
                if count % 500 == 0 or count == len(queries):
                    print(f"Linked {count}/{len(queries)} new candidates", flush=True)
    output.mkdir(parents=True)
    path = output / "links.jsonl"
    with path.open("w", encoding="utf8", newline="\n") as stream:
        for row in links:
            stream.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    code = [Path("scripts") / name for name in ("audit_dental_candidate_links.py",
            "audit_roboflow_candidates.py", "audit_dental_split_leakage.py")]
    config = {"seed": 42, "workers": workers, "input_sha256": hashes, "links_sha256": digest(path),
              "code_sha256": {p.as_posix(): digest(p) for p in code}, "links": len(links)}
    (output / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CROSS_AUDIT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    build(args.output, args.workers)


if __name__ == "__main__":
    main()
