"""Find cross-split photo copies with independent local-feature retrieval."""

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


SIZE, FEATURES, TABLES, BITS = 512, 500, 8, 16
VERSION = "orb-lsh-v1"


def read_gray(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot read {path}")
    h, w = image.shape
    if max(h, w) > SIZE:
        image = cv2.resize(image, (max(1, round(w * SIZE / max(h, w))),
                                   max(1, round(h * SIZE / max(h, w)))), interpolation=cv2.INTER_AREA)
    return image


def describe(image):
    orb = cv2.ORB_create(nfeatures=FEATURES, fastThreshold=12, edgeThreshold=15)
    points, descriptors = orb.detectAndCompute(image, None)
    if descriptors is None:
        return np.empty((0, 2), np.float32), np.empty((0, 32), np.uint8)
    return np.asarray([p.pt for p in points], np.float32), descriptors


def manifest(data):
    provenance = json.loads((data / "provenance.json").read_text(encoding="utf8"))
    rows = []
    for split in ("train", "valid", "test"):
        for line in (data / f"{split}.txt").read_text(encoding="utf8").splitlines():
            if not line:
                continue
            path = Path(line)
            row = provenance[path.stem]
            if row["split"] != split:
                raise ValueError("Split mismatch")
            rows.append({"id": path.stem, "path": str(path), "split": split, "sources": row["sources"]})
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate image ID")
    digest = hashlib.sha256(json.dumps([VERSION, SIZE, FEATURES, rows], sort_keys=True).encode()).hexdigest()
    return rows, digest


def cache_features(rows, digest, output):
    path, meta = output / "features.npz", output / "features.json"
    if path.exists() and not meta.exists():
        raise ValueError("Feature cache metadata is missing")
    if meta.exists() and json.loads(meta.read_text())["digest"] != digest:
        raise ValueError("Feature cache does not match the view")
    if not path.exists():
        points, descriptors, shapes, offsets = [], [], [], [0]
        for i, row in enumerate(rows):
            image = read_gray(row["path"])
            p, d = describe(image)
            points.append(p)
            descriptors.append(d)
            shapes.append(image.shape)
            offsets.append(offsets[-1] + len(d))
            if (i + 1) % 1000 == 0:
                print(f"Described {i + 1}/{len(rows)} images", flush=True)
        np.savez(path, points=np.concatenate(points), descriptors=np.concatenate(descriptors),
                 shapes=np.asarray(shapes), offsets=np.asarray(offsets))
        meta.write_text(json.dumps({"version": VERSION, "digest": digest}), encoding="utf8")
    with np.load(path) as cache:
        return {key: cache[key] for key in cache.files}


def hash_codes(descriptors, bits):
    if not len(descriptors):
        return np.empty((0, TABLES), dtype=np.uint16)
    selected = np.unpackbits(descriptors, axis=1)[:, bits]
    packed = np.packbits(selected, axis=2)
    return packed.copy().view("<u2").reshape(-1, TABLES)


def build_tables(cache):
    rng = np.random.default_rng(42)
    bits = np.stack([rng.choice(256, BITS, replace=False) for _ in range(TABLES)])
    desc, offsets = cache["descriptors"], cache["offsets"]
    codes = np.concatenate([hash_codes(desc[i:i + 20000], bits) for i in range(0, len(desc), 20000)])
    ids = np.repeat(np.arange(len(offsets) - 1, dtype=np.uint32), np.diff(offsets))
    tables = []
    # One posting per image and hash value keeps repeated texture from dominating votes.
    shift = max(1, (len(offsets) - 1).bit_length())
    for band in range(TABLES):
        pairs = np.unique((codes[:, band].astype(np.uint64) << shift) | ids)
        keys = (pairs >> shift).astype(np.int64)
        posting = (pairs & ((1 << shift) - 1)).astype(np.int32)
        counts = np.bincount(keys, minlength=1 << BITS)
        bounds = np.concatenate(([0], np.cumsum(counts)))
        weight = np.log1p(len(offsets) / (1 + counts))
        tables.append((posting, bounds, weight))
    return bits, tables


def votes_for(desc, bits, tables, n_images):
    codes = hash_codes(desc, bits)
    votes = np.zeros(n_images, dtype=np.float64)
    for band, (posting, bounds, weight) in enumerate(tables):
        keys = np.unique(codes[:, band]).astype(np.int64)
        starts, lengths = bounds[keys], bounds[keys + 1] - bounds[keys]
        total = int(lengths.sum())
        if not total:
            continue
        positions = np.repeat(starts - np.cumsum(lengths) + lengths, lengths) + np.arange(total)
        votes += np.bincount(posting[positions], weights=np.repeat(weight[keys], lengths), minlength=n_images)
    return votes


def correlation(a, b):
    a, b = a.astype(np.float32).ravel(), b.astype(np.float32).ravel()
    a, b = a - a.mean(), b - b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 1e-6 else 0.


def verify(pa, da, image_a, pb, db, shape_b, path_b):
    if len(da) < 2 or len(db) < 2:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [m for pair in pairs if len(pair) == 2 for m, n in [pair] if m.distance < .75 * n.distance]
    if len(good) < 20:
        return None
    a = np.float32([pa[m.queryIdx] for m in good])
    b = np.float32([pb[m.trainIdx] for m in good])
    h, mask = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
    if h is None or mask is None or not np.isfinite(h).all():
        return None
    keep = mask.ravel().astype(bool)
    if keep.sum() < 18 or keep.mean() < .35:
        return None
    def spread(points, shape):
        return cv2.contourArea(cv2.convexHull(points)) / np.prod(shape)
    if min(spread(a[keep], image_a.shape), spread(b[keep], shape_b)) < .08:
        return None
    try:
        inverse = np.linalg.inv(h)
    except np.linalg.LinAlgError:
        return None
    ah, aw = image_a.shape
    bh, bw = shape_b
    mask_b = cv2.warpPerspective(np.ones((ah, aw), np.uint8), h, (bw, bh))
    mask_a = cv2.warpPerspective(np.ones((bh, bw), np.uint8), inverse, (aw, ah))
    overlap = (float(mask_a.mean()), float(mask_b.mean()))
    if min(overlap) < .15 or max(overlap) < .60:
        return None
    image_b = path_b() if callable(path_b) else path_b if isinstance(path_b, np.ndarray) else read_gray(path_b)
    warped = cv2.warpPerspective(image_a, h, (bw, bh))
    valid = cv2.erode(mask_b, np.ones((5, 5), np.uint8)).astype(bool)
    corr = correlation(warped[valid], image_b[valid])
    if corr < .70:
        return None
    return {"inliers": int(keep.sum()), "inlier_fraction": round(float(keep.mean()), 3),
            "correlation": round(corr, 3), "overlap": [round(v, 3) for v in overlap]}


def control_check(rows, cache, output, count, top):
    bits, tables = build_tables(cache)
    points, desc, offsets = cache["points"], cache["descriptors"], cache["offsets"]
    indices = sorted((i for i, r in enumerate(rows) if r["split"] == "train"),
                     key=lambda i: hashlib.sha256(rows[i]["id"].encode()).digest())[:count]
    stats = {}
    for i in indices:
        original = read_gray(rows[i]["path"])
        h, w = original.shape
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), 20, 1)
        rotated = cv2.warpAffine(original, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        cropped = original[h // 6: h - h // 6, w // 6: w - w // 6]
        variants = {"original": original, "rotation_20": rotated, "flip": cv2.flip(original, 1),
                    "crop_67": cropped, "brightness": cv2.convertScaleAbs(original, alpha=.65, beta=18)}
        ref = (points[offsets[i]:offsets[i + 1]], desc[offsets[i]:offsets[i + 1]])
        for name, image in variants.items():
            c = stats.setdefault(name, {"queries": 0, "retrieved": 0, "verified": 0})
            c["queries"] += 1
            retrieved = verified = False
            for oriented in (image, cv2.flip(image, 1)):
                p, d = describe(oriented)
                votes = votes_for(d, bits, tables, len(rows))
                k = min(top, len(votes))
                candidates = np.argpartition(votes, -k)[-k:]
                if i in candidates:
                    retrieved = True
                    if verify(p, d, oriented, *ref, cache["shapes"][i], rows[i]["path"]):
                        verified = True
            c["retrieved"] += retrieved
            c["verified"] += verified
    report = {"scope": "Synthetic variants of training images; original indexed as a positive control.",
              "top_per_orientation": top, "variants": stats}
    (output / "controls.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


def scan(rows, cache, output, limit=None, top=15, workers=4):
    bits, tables = build_tables(cache)
    points, desc, offsets = cache["points"], cache["descriptors"], cache["offsets"]
    splits = np.asarray([row["split"] for row in rows])
    queries = [i for i, r in enumerate(rows) if r["split"] != "train"]
    if limit:
        queries = sorted(queries, key=lambda i: hashlib.sha256(rows[i]["id"].encode()).digest())[:limit]
    def check_query(i):
        cv2.setRNGSeed(42)
        image = read_gray(rows[i]["path"])
        flipped = cv2.flip(image, 1)
        fp, fd = describe(flipped)
        original = (points[offsets[i]:offsets[i + 1]], desc[offsets[i]:offsets[i + 1]], image)
        mirror = (fp, fd, flipped)
        allowed = (splits == "train") | ((splits == "valid") & (rows[i]["split"] == "test"))
        candidates = []
        for orientation, query in enumerate((original, mirror)):
            votes = votes_for(query[1], bits, tables, len(rows))
            votes[~allowed] = 0
            k = min(top, int((votes > 0).sum()))
            if k:
                indices = np.argpartition(votes, -k)[-k:]
                candidates.extend((float(votes[j]), int(j), orientation) for j in indices)
        used, matches = set(), []
        for _, j, orientation in sorted(candidates, reverse=True):
            if j in used:
                continue
            used.add(j)
            query = (original, mirror)[orientation]
            ref = (points[offsets[j]:offsets[j + 1]], desc[offsets[j]:offsets[j + 1]])
            proof = verify(*query, *ref, cache["shapes"][j], rows[j]["path"])
            if proof:
                matches.append({"query": rows[i]["id"], "reference": rows[j]["id"],
                              "splits": [rows[i]["split"], rows[j]["split"]],
                              "sources": [rows[i]["sources"], rows[j]["sources"]],
                              "flipped": bool(orientation), **proof})
        return matches

    found = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n, matches in enumerate(pool.map(check_query, queries), 1):
            found.extend(matches)
            if n % 100 == 0:
                print(f"Checked {n}/{len(queries)} queries, {len(found)} pairs", flush=True)
    report = {"version": VERSION, "queries": len(queries), "top_per_orientation": top,
              "pairs": found, "limitations": "Candidate retrieval and geometric thresholds can miss copies. "
              "Pairs require visual confirmation. Different photos of one patient remain undetected."}
    (output / "pairs.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


def review_pairs(rows, report, output, limit=24):
    lookup = {row["id"]: row for row in rows}
    pairs = sorted(report["pairs"], key=lambda p: (-p["correlation"], p["query"], p["reference"]))
    chosen, seen = [], set()
    # Include high and borderline scores from distinct queries for visual review.
    for pool in (pairs, sorted(pairs, key=lambda p: (p["correlation"], p["query"]))):
        for pair in pool:
            if len(chosen) >= limit or len(chosen) >= (limit // 2 if pool is pairs else limit):
                break
            if pair["query"] not in seen:
                chosen.append(pair)
                seen.add(pair["query"])
    try:
        font = ImageFont.truetype("segoeui.ttf", 15)
    except OSError:
        font = ImageFont.load_default(size=15)
    for start in range(0, len(chosen), 6):
        sheet = Image.new("RGB", (1360, 890), "#182332")
        draw = ImageDraw.Draw(sheet)
        draw.text((10, 5), "Cross-split candidate pairs | source and split shown below each image", font=font, fill="white")
        for k, pair in enumerate(chosen[start:start + 6]):
            x, y = (k % 2) * 680, 35 + (k // 2) * 282
            for side, key in enumerate(("query", "reference")):
                row = lookup[pair[key]]
                with Image.open(row["path"]) as raw:
                    image = ImageOps.contain(raw.convert("RGB"), (326, 225))
                sheet.paste(image, (x + side * 335 + (330 - image.width) // 2, y + (225 - image.height) // 2))
                label = f'{row["split"]} {row["sources"][0]} | {row["id"][:14]}'
                draw.text((x + side * 335 + 4, y + 228), label, font=font, fill="#d4deeb")
            draw.text((x + 4, y + 249), f'corr {pair["correlation"]:.3f} | {pair["inliers"]} inliers',
                      font=font, fill="#f5b354")
        sheet.save(output / f"pair_review_{start // 6 + 1}.jpg", quality=94)


def summarize_pairs(report):
    def summarize(pairs):
        by_split = defaultdict(set)
        by_source = defaultdict(set)
        train_linked = defaultdict(set)
        parent = {}

        def root(x):
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for p in pairs:
            a, b = p["query"], p["reference"]
            by_split["/".join(p["splits"])].add(a)
            by_source[p["sources"][0][0]].add(a)
            if p["splits"][1] == "train":
                train_linked[p["splits"][0]].add(a)
            parent[root(a)] = root(b)
        training_roots = {root(p["reference"]) for p in pairs if p["splits"][1] == "train"}
        connected = {p["query"] for p in pairs if root(p["query"]) in training_roots}
        return {"pairs": len(pairs), "unique_queries": len({p["query"] for p in pairs}),
                "queries_by_split_pair": {k: len(v) for k, v in sorted(by_split.items())},
                "direct_train_linked_queries": {k: len(v) for k, v in sorted(train_linked.items())},
                "queries_connected_to_train": len(connected),
                "query_sources": {k: len(v) for k, v in sorted(by_source.items())}}

    strong = [p for p in report["pairs"] if p["correlation"] >= .95 and p["inliers"] >= 35
              and p["inlier_fraction"] >= .5]
    return {"queries_scanned": report["queries"], "all_candidates": summarize(report["pairs"]),
            "high_agreement_candidates": summarize(strong),
            "high_agreement_rule": "Correlation >= 0.95, at least 35 inliers and inlier fraction >= 0.5.",
            "limitations": report["limitations"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/detection/v3_family_agreement"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Check a deterministic subset of queries")
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--controls-only", type=int, help="Check synthetic copies of this many training images")
    args = parser.parse_args()
    if (args.top < 1 or args.workers < 1 or (args.limit is not None and args.limit < 1)
            or (args.controls_only is not None and args.controls_only < 1)):
        parser.error("top, workers and limit must be positive")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    rows, digest = manifest(args.data)
    cache = cache_features(rows, digest, args.output)
    if args.controls_only:
        print(json.dumps(control_check(rows, cache, args.output, args.controls_only, args.top), indent=2))
        return
    report = scan(rows, cache, args.output, args.limit, args.top, args.workers)
    (args.output / "summary.json").write_text(json.dumps(summarize_pairs(report), indent=2), encoding="utf8")
    review_pairs(rows, report, args.output)
    print(f'{report["queries"]} queries, {len(report["pairs"])} candidate pairs, {time.monotonic() - start:.1f}s')


if __name__ == "__main__":
    main()
