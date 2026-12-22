"""Check dHash candidates from the class-balance audit using geometric features.

Requires OpenCV, NumPy and Pillow. The output flags candidates for inspection.
"""

import argparse
import collections
import functools
import io
import json
import zipfile
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps


def compare_features(detector, matcher, read, source, name, reference):
    a, da, shape_a = read("gingivitis", name)
    b, db, shape_b = read(source, reference)
    if da is None or db is None or len(db) < 2:
        return 0, 0, 0.0, 0.0
    matches = [m for pair in matcher.knnMatch(da, db, k=2) if len(pair) == 2
               for m, n in [pair] if m.distance < 0.75 * n.distance]
    if len(matches) < 8:
        return len(matches), 0, 0.0, 0.0
    pa = np.float32([a[m.queryIdx].pt for m in matches])
    pb = np.float32([b[m.trainIdx].pt for m in matches])
    _, inliers = cv2.findHomography(pa, pb, cv2.RANSAC, 4.0)
    if inliers is None:
        return len(matches), 0, 0.0, 0.0
    keep = inliers.ravel().astype(bool)

    def coverage(points, shape):
        return cv2.contourArea(cv2.convexHull(points)) / (shape[0] * shape[1]) if len(points) >= 3 else 0.0

    return len(matches), int(keep.sum()), coverage(pa[keep], shape_a), coverage(pb[keep], shape_b)


def lineage_summary(rows, results):
    parent = {row["image"]: row["image"] for row in rows}

    def root(name):
        while parent[name] != name:
            name = parent[name]
        return name

    for result in results:
        if result["strong"] and result["source"] == "gingivitis":
            parent[root(result["image"])] = root(result["reference"])
    groups = collections.defaultdict(set)
    for row in rows:
        groups[root(row["image"])].add(row["split"])
    return {"candidate_lineages": len(groups),
            "lineages_crossing_splits": sum(len(splits) > 1 for splits in groups.values()),
            "train_only_lineages": sum(splits == {"train"} for splits in groups.values())}


def save_strong_sheet(path, results, readers):
    strong = [r for r in results if r["strong"] and r["source"] == "gingivitis"]
    if not strong:
        return
    canvas = Image.new("RGB", (800, 230 * len(strong)), "white")
    draw = ImageDraw.Draw(canvas)
    for i, row in enumerate(strong):
        for column, name in enumerate((row["image"], row["reference"])):
            with Image.open(io.BytesIO(readers["gingivitis"](name))) as original:
                image = ImageOps.exif_transpose(original).convert("RGB")
                image.thumbnail((390, 200), Image.Resampling.LANCZOS)
                canvas.paste(image, (column * 400 + (400 - image.width) // 2, i * 230))
        draw.text((8, i * 230 + 205), f"{i + 1}: {row['inliers']} inliers, {row['split']}", fill="black")
    canvas.save(path, quality=90)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--balance", type=Path, default=Path("data/external/research_candidates/balance"))
    args = parser.parse_args()
    rows = [json.loads(line) for line in (args.balance / "gingivitis_records.jsonl").read_text(encoding="utf-8").splitlines()]
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    detector = cv2.SIFT_create(nfeatures=1000)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    with ExitStack() as stack:
        archives = {source: stack.enter_context(zipfile.ZipFile(path)).read for source, path in {
            "gingivitis": "data/external/research_candidates/GingivitisSeg.zip",
            "school": "data/dataset.zip", "hibogi": "data/external/hibogi/source_mirror.zip"}.items()}
        archives["kaggle"] = lambda name: (Path("data/external/kaggle_oral_diseases_annotated_v3") / name).read_bytes()

        @functools.lru_cache(maxsize=500)
        def features(source, name):
            with Image.open(io.BytesIO(archives[source](name))) as original:
                image = ImageOps.exif_transpose(original).convert("L")
                image.thumbnail((512, 512), Image.Resampling.LANCZOS)
                pixels = np.asarray(image)
            points, descriptors = detector.detectAndCompute(pixels, None)
            return points, descriptors, pixels.shape

        results = []
        for row in rows:
            candidates = dict(row["near_reference"])
            if row["near_internal"]:
                candidates["gingivitis"] = row["near_internal"]
            for source, (_, reference) in candidates.items():
                matches, inliers, ca, cb = compare_features(detector, matcher, features, source, row["image"], reference)
                strong = inliers >= 20 and inliers >= 0.35 * matches and min(ca, cb) >= 0.02
                results.append({"source": source, "image": row["image"], "reference": reference,
                                "split": row["split"], "matches": matches, "inliers": inliers,
                                "coverage": [ca, cb], "strong": strong})
        save_strong_sheet(args.balance / "gingivitis_geometric_strong.jpg", results, archives)

    with (args.balance / "geometric_matches.jsonl").open("w", encoding="utf-8") as output:
        for result in results:
            output.write(json.dumps(result) + "\n")
    summary = {"candidates": dict(collections.Counter(r["source"] for r in results)),
               "strong": dict(collections.Counter(r["source"] for r in results if r["strong"])),
               **lineage_summary(rows, results)}
    (args.balance / "geometric_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
