"""Compare isolation-forest color outliers with the existing family-based screen.

The forest uses only measured pixels. Source-specific scores are also computed
where enough images exist. Neither score changes a split or a family.
"""

import argparse
import hashlib
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from audit_dental_pixel_quality import font, jsonl, write_json
from filter_dental_augmentations import AUDIT, FOREST_FEATURES, ROOT
from match_dental_photo_families import file_hash
from merge_dental_candidates import write_lines

OUTPUT = Path("data/audits/dental_color_forest_v1")
RESULTS = Path("ml/results/dental_augmentation_filter_v1")
TREES, SUBSAMPLE, SEED = 200, 256, 42


def path_correction(n):
    if n <= 1:
        return 0.
    return 2 * sum(1 / i for i in range(1, n)) - 2 * (n - 1) / n


def isolation_scores(values, trees=TREES, subsample=SUBSAMPLE, seed=SEED):
    """Standard random isolation trees, with average leaf path correction."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all() or len(x) < 2:
        raise ValueError("Expected at least two finite feature rows")
    sample_size = min(subsample, len(x))
    if sample_size < 2 or trees < 1:
        raise ValueError("Invalid forest size")
    max_depth = math.ceil(math.log2(sample_size))
    correction = [path_correction(n) for n in range(sample_size + 1)]
    rng = np.random.default_rng(seed)

    def grow(data, depth):
        if len(data) <= 1 or depth >= max_depth:
            return (None, depth + correction[len(data)])
        low, high = data.min(axis=0), data.max(axis=0)
        varying = np.flatnonzero(high > low)
        if not len(varying):
            return (None, depth + correction[len(data)])
        feature = int(rng.choice(varying))
        split = float(rng.uniform(low[feature], high[feature]))
        left = data[:, feature] < split
        if not left.any() or left.all():
            return (None, depth + correction[len(data)])
        return (feature, split, grow(data[left], depth + 1), grow(data[~left], depth + 1))

    def lengths(tree, data, indices, total):
        if tree[0] is None:
            total[indices] += tree[1]
            return
        feature, split, left, right = tree
        mask = data[indices, feature] < split
        if mask.any():
            lengths(left, data, indices[mask], total)
        if not mask.all():
            lengths(right, data, indices[~mask], total)

    total = np.zeros(len(x))
    indices = np.arange(len(x))
    for _ in range(trees):
        tree = grow(x[rng.choice(len(x), sample_size, replace=False)], 0)
        lengths(tree, x, indices, total)
    return np.power(2., -(total / trees) / correction[sample_size])


def percentiles(scores):
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    end = np.cumsum(counts)
    return ((end - counts / 2) / len(scores))[inverse]


def load_metrics(audit, root):
    run = json.loads((audit / "run.json").read_text(encoding="utf8"))
    if run["parent_run_sha256"] != file_hash(root / "run.json"):
        raise ValueError("Color audit belongs to another grouped view")
    for name, digest in run["outputs"].items():
        if file_hash(audit / name) != digest:
            raise ValueError(f"Color audit checksum mismatch: {name}")
    rows = list(jsonl(audit / "metrics.jsonl"))
    if len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate color records")
    return sorted(rows, key=lambda r: r["image_id"])


def fit(root, audit, output):
    if output.exists():
        raise FileExistsError(output)
    rows = load_metrics(audit, root)
    x = np.array([[r["metrics"][key] for key in FOREST_FEATURES] for r in rows])
    global_scores = isolation_scores(x)
    global_rank = percentiles(global_scores)
    source_scores = global_scores.copy()
    source_rank = global_rank.copy()
    by_source = defaultdict(list)
    for i, row in enumerate(rows):
        by_source[row["source"]].append(i)
    for source, indices in sorted(by_source.items()):
        if len(indices) >= SUBSAMPLE:
            scores = isolation_scores(x[indices])
            source_scores[indices] = scores
            source_rank[indices] = percentiles(scores)
    scored = [{"image_id": row["image_id"], "source": row["source"],
               "global_score": float(global_scores[i]), "global_rank": float(global_rank[i]),
               "source_score": float(source_scores[i]), "source_rank": float(source_rank[i])}
              for i, row in enumerate(rows)]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=output.name + ".building-", dir=output.parent) as tmp:
        stage = Path(tmp) / "forest"
        stage.mkdir()
        write_lines(stage / "scores.jsonl", scored)
        write_json(stage / "run.json", {"audit_sha256": file_hash(audit / "run.json"),
                   "script_sha256": file_hash(Path(__file__)), "numpy": np.__version__,
                   "features": FOREST_FEATURES, "trees": TREES, "subsample": SUBSAMPLE,
                   "seed": SEED, "source_minimum": SUBSAMPLE,
                   "source_counts": {k: len(v) for k, v in by_source.items()},
                   "scores_sha256": file_hash(stage / "scores.jsonl")})
        os.replace(stage, output)
    return {"records": len(rows), "sources": len(by_source)}


def load_scores(output, audit):
    run = json.loads((output / "run.json").read_text(encoding="utf8"))
    if (run["audit_sha256"] != file_hash(audit / "run.json")
            or run["scores_sha256"] != file_hash(output / "scores.jsonl")):
        raise ValueError("Forest scores do not match the color audit")
    return {r["image_id"]: r for r in jsonl(output / "scores.jsonl")}


def sample(root, audit, forest, output):
    # Keep previously viewed pilot examples out of this blind forest sample.
    from audit_dental_augmentation_filter import render_sample

    scores = load_scores(forest, audit)
    seen = set()
    for path in (Path("data/audits/dental_augmentation_sample_v1/sample.json"),
                 Path("data/audits/dental_augmentation_flags_review_v1/sample.json")):
        if path.exists():
            seen.update(json.loads(path.read_text(encoding="utf8"))["ids"])
    bands = {"top": [], "upper": [], "middle": [], "low": []}
    for ident, row in scores.items():
        if ident in seen:
            continue
        rank = row["source_rank"]
        band = "top" if rank >= .99 else "upper" if rank >= .95 else "middle" if rank >= .80 else "low"
        bands[band].append(ident)
    rank = lambda ident: hashlib.sha256(f"{SEED}:{ident}".encode()).digest()
    ids = [i for band in bands.values() for i in sorted(band, key=rank)[:24]]
    ids.sort(key=rank)
    render_sample(root, output, {"ids": ids, "bands": {k: len(v) for k, v in bands.items()},
                  "seed": SEED, "forest_run_sha256": file_hash(forest / "run.json")})
    return {"sampled": len(ids), "bands": {k: len(v) for k, v in bands.items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fit", "sample"))
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--audit", type=Path, default=AUDIT)
    p.add_argument("--forest", type=Path, default=OUTPUT)
    p.add_argument("--output", type=Path, default=Path("data/audits/dental_color_forest_sample_v1"))
    args = p.parse_args()
    result = (fit(args.root, args.audit, args.forest) if args.action == "fit" else
              sample(args.root, args.audit, args.forest, args.output))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
