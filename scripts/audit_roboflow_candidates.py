"""Audit pinned Roboflow exports against the local dental registry without changing it."""

import argparse
import hashlib
import io
import json
import math
import os
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont, ImageOps

from aidl_ml.datasets.manifest import ImageStore
from audit_dental_split_leakage import SIZE, build_tables, correlation, describe, votes_for
from build_dental_registry import TRANSFORMS, canonical_class, project_boxes


ARCHIVES = {
    "missing_tooth": "Missing Tooth.v6i.yolov8.zip",
    "seer": "Tooth Discoloration.v20i.yolov8.zip",
    "sultan": "Tooth discoloration.v1i.coco-segmentation.zip",
    "oral_diseases": "oral-diseases.v3-no-preprocessing.yolov8.zip",
    "oral_detector": "ORAL DETECTOR.v3i.yolov8.zip",
    "teeth_calculus": "Teeth Calculus.v2i.yolov8.zip",
    "yolo_dental": "YOLOv5 Obj ddt.v12i.yolov8.zip",
}
CLASSES = ("caries", "calculus", "hypodontia", "mouth_ulcer", "tooth_discoloration",
           "gingivitis", "plaque")
COLORS = ("#ef4444", "#f59e0b", "#a855f7", "#06b6d4", "#22c55e", "#ec4899", "#3b82f6")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ROOT = Path("data/external/roboflow/candidate_audit_v2")
REGISTRY = Path("data/curated/dental_registry_v1/manifest.jsonl")
CACHE = Path("data/audits/dental_photo_families_v1")
SPLIT = Path("data/splits/dental_family_agreement_v1/assignments.jsonl")
FLIP = TRANSFORMS[Image.Transpose.FLIP_LEFT_RIGHT]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf8")


def load_lines(path):
    with path.open(encoding="utf8") as stream:
        return list(map(json.loads, stream))


def target(label, source=None):
    # Numeric and generic tooth labels still stay unmapped. Explicit policy
    # aliases retain their original spelling in each recovered annotation.
    if source == "lna_v6" and label == "discoloration":
        return "tooth_discoloration"
    value, _ = canonical_class(label)
    return value if value in CLASSES else None


def box_annotation(label, box, source=None):
    category = target(label, source)
    if not category or len(box) != 4 or not all(math.isfinite(float(v)) for v in box):
        return None
    x1, y1, x2, y2 = map(float, box)
    x1, y1, x2, y2 = max(0., x1), max(0., y1), min(1., x2), min(1., y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return {"target": category, "label": str(label), "box": [x1, y1, x2, y2]}


def read_export(source, archive):
    names = set(archive.namelist())
    rows, labels, formats, invalid = [], Counter(), Counter(), 0
    if "data.yaml" in names:
        config = yaml.safe_load(archive.read("data.yaml"))
        classes = config["names"]
        if isinstance(classes, dict):
            classes = [classes[i] for i in range(len(classes))]
        images = sorted(n for n in names if "/images/" in n and PurePosixPath(n).suffix.lower() in IMAGE_SUFFIXES)
        for member in images:
            label_path = str(PurePosixPath(member.replace("/images/", "/labels/")).with_suffix(".txt"))
            boxes = []
            if label_path in names:
                for line in archive.read(label_path).decode("utf-8-sig").splitlines():
                    if not line.strip():
                        continue
                    try:
                        fields = line.split()
                        label = classes[int(fields[0])]
                        coords = list(map(float, fields[1:]))
                        if not all(math.isfinite(v) for v in coords):
                            raise ValueError("Non-finite annotation")
                        if len(coords) == 4:
                            x, y, w, h = coords
                            bounds, kind = (x-w/2, y-h/2, x+w/2, y+h/2), "yolo_box"
                        elif len(coords) >= 6 and len(coords) % 2 == 0:
                            xs, ys = coords[::2], coords[1::2]
                            bounds, kind = (min(xs), min(ys), max(xs), max(ys)), "yolo_polygon_bounds"
                        else:
                            raise ValueError("Invalid YOLO annotation length")
                        labels[label] += 1
                        formats[kind] += 1
                        ann = box_annotation(label, bounds, source)
                        if ann:
                            boxes.append({**ann, "kind": kind})
                    except (ValueError, IndexError):
                        invalid += 1
            rows.append({"source": source, "member": member, "boxes": boxes, "label_file": label_path in names})
    else:
        for name in sorted(n for n in names if n.endswith("_annotations.coco.json")):
            data = json.loads(archive.read(name))
            categories = {c["id"]: c["name"] for c in data["categories"]}
            grouped = defaultdict(list)
            for ann in data["annotations"]:
                grouped[ann["image_id"]].append(ann)
            folder = str(PurePosixPath(name).parent)
            for im in sorted(data["images"], key=lambda x: x["file_name"]):
                member = str(PurePosixPath(folder) / im["file_name"])
                if member not in names:
                    invalid += 1
                    continue
                boxes = []
                for a in grouped[im["id"]]:
                    try:
                        label = categories[a["category_id"]]
                        labels[label] += 1
                        formats["coco_bbox"] += 1
                        x, y, w, h = a["bbox"]
                        iw, ih = im["width"], im["height"]
                        ann = box_annotation(label, (x/iw, y/ih, (x+w)/iw, (y+h)/ih), source)
                        if ann:
                            boxes.append({**ann, "kind": "coco_bbox"})
                    except (KeyError, ValueError, ZeroDivisionError):
                        invalid += 1
                rows.append({"source": source, "member": member, "boxes": boxes, "label_file": True})
    if not rows or len({r["member"] for r in rows}) != len(rows):
        raise ValueError(f"Invalid or repeated image paths in {source}")
    return rows, {"original_box_labels": dict(labels), "geometry_formats": dict(formats),
                  "invalid_annotations": invalid}


def gray(raw):
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    if im is None:
        raise ValueError("Unreadable image")
    h, w = im.shape
    if max(h, w) > SIZE:
        im = cv2.resize(im, (max(1, round(w*SIZE/max(h, w))), max(1, round(h*SIZE/max(h, w)))),
                        interpolation=cv2.INTER_AREA)
    return im


def verify_alignment(pa, da, image_a, pb, db, shape_b, read_b, flipped):
    """Geometrically verify an ORB match and return a normalized source-to-reference transform."""
    if min(len(da), len(db)) < 2:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [m for pair in pairs if len(pair) == 2 for m, n in [pair] if m.distance < .75*n.distance]
    if len(good) < 20:
        return None
    a = np.float32([pa[m.queryIdx] for m in good])
    b = np.float32([pb[m.trainIdx] for m in good])
    h, mask = cv2.findHomography(a, b, cv2.RANSAC, 3.)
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
    mb = cv2.warpPerspective(np.ones((ah, aw), np.uint8), h, (bw, bh))
    ma = cv2.warpPerspective(np.ones((bh, bw), np.uint8), inverse, (aw, ah))
    if min(float(ma.mean()), float(mb.mean())) < .15 or max(float(ma.mean()), float(mb.mean())) < .60:
        return None
    image_b = read_b()
    warped = cv2.warpPerspective(image_a, h, (bw, bh))
    valid = cv2.erode(mb, np.ones((5, 5), np.uint8)).astype(bool)
    if not valid.any():
        return None
    corr = correlation(warped[valid], image_b[valid])
    if corr < .70:
        return None
    transform = np.diag([1/bw, 1/bh, 1.]) @ h @ np.diag([aw, ah, 1.])
    if flipped:
        transform = transform @ FLIP
    if abs(transform[2, 2]) < 1e-9:
        return None
    transform /= transform[2, 2]
    return {"correlation": round(corr, 4), "inliers": int(keep.sum()),
            "inlier_fraction": round(float(keep.mean()), 4), "transform": transform.tolist()}


def strong(proof):
    return proof and proof["correlation"] >= .95 and proof["inliers"] >= 35 and proof["inlier_fraction"] >= .5


def top_indices(votes, start, end, count):
    if end <= start:
        return []
    v = votes[start:end]
    k = min(count, int((v > 0).sum()))
    if not k:
        return []
    return [start + int(i) for i in np.argpartition(v, -k)[-k:]]


class Union:
    def __init__(self, n):
        self.parent = list(range(n))

    def root(self, a):
        while a != self.parent[a]:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def join(self, a, b):
        a, b = self.root(a), self.root(b)
        self.parent[max(a, b)] = min(a, b)


def overlap(a, b):
    ax, ay, aX, aY = a
    bx, by, bX, bY = b
    inter = max(0., min(aX, bX)-max(ax, bx)) * max(0., min(aY, bY)-max(ay, by))
    area_a, area_b = (aX-ax)*(aY-ay), (bX-bx)*(bY-by)
    return inter / max(1e-9, area_a+area_b-inter), inter / max(1e-9, min(area_a, area_b))


def agreement(candidate, reference):
    """Greedy one-to-one matches by IoU within each finding."""
    possibilities = []
    for i, a in enumerate(candidate):
        for j, b in enumerate(reference):
            if a["target"] == b["target"]:
                iou, containment = overlap(a["box"], b["box"])
                if containment >= .5:
                    possibilities.append((iou, containment, i, j))
    used_a, used_b, matches = set(), set(), []
    for iou, containment, i, j in sorted(possibilities, reverse=True):
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            matches.append({"target": candidate[i]["target"], "iou": round(iou, 4),
                            "containment": round(containment, 4), "reference_source": reference[j]["source"]})
    return matches


def run(args):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        archives, candidates, inventory = {}, [], {}
        for source, filename in ARCHIVES.items():
            path = args.archives / filename
            archive = stack.enter_context(zipfile.ZipFile(path))
            archives[source] = archive
            rows, info = read_export(source, archive)
            if args.limit:
                rows = sorted(rows, key=lambda r: hashlib.sha256(r["member"].encode()).digest())[:args.limit]
            inventory[source] = {**info, "archive_sha256": digest(path), "archive_bytes": path.stat().st_size,
                                 "images_scanned": len(rows)}
            candidates.extend(rows)

        query_start = args.start or 0
        stop = len(candidates) if args.stop is None else args.stop
        if not 0 <= query_start < stop <= len(candidates):
            raise ValueError("Invalid candidate query range")
        shard = args.start is not None or args.stop is not None
        config = {"script_sha256": digest(Path(__file__)), "registry_sha256": digest(REGISTRY),
                  "feature_metadata": json.loads((CACHE / "features.json").read_text(encoding="utf8")),
                  "archive_sha256": {s: v["archive_sha256"] for s, v in inventory.items()},
                  "limit": args.limit, "workers": args.workers}
        if shard:
            config["query_range"] = [query_start, stop]
        config_path = args.output / "run_config.json"
        if config_path.exists():
            if not args.resume or json.loads(config_path.read_text(encoding="utf8")) != config:
                raise ValueError("Existing run configuration differs or --resume was omitted")
        else:
            write_json(config_path, config)
        print(f"Loaded {len(candidates)} candidate images after {time.monotonic()-started:.0f}s", flush=True)

        old = sorted(load_lines(REGISTRY), key=lambda r: r["image_id"])
        meta = json.loads((CACHE / "features.json").read_text(encoding="utf8"))
        if meta["registry_sha256"] != digest(REGISTRY):
            raise ValueError("Existing feature cache does not match the registry")
        with np.load(CACHE / "features.npz") as f:
            cached = {k: f[k] for k in f.files}
        if len(cached["offsets"]) != len(old)+1:
            raise ValueError("Existing feature cache has a different number of images")
        stores = {}
        for row in old:
            ref = row["image_ref"]
            if ref["path"] not in stores:
                stores[ref["path"]] = stack.enter_context(ImageStore(Path(ref["path"])))

        @lru_cache(maxsize=256)
        def raw_image(index):
            if index >= len(old):
                row = candidates[index-len(old)]
                return archives[row["source"]].read(row["member"])
            ref = old[index]["image_ref"]
            with stores[ref["path"]].open(ref["member"]) as stream:
                return stream.read()

        @lru_cache(maxsize=256)
        def image_gray(index):
            return gray(raw_image(index))

        points, desc, shapes, offsets = [], [], [], [0]
        for i, row in enumerate(candidates):
            raw = archives[row["source"]].read(row["member"])
            row["sha256"] = hashlib.sha256(raw).hexdigest()
            im = gray(raw)
            p, d = describe(im)
            points.append(p)
            desc.append(d)
            shapes.append(im.shape)
            offsets.append(offsets[-1]+len(d))
            if (i+1) % 2000 == 0:
                print(f"Features {i+1}/{len(candidates)}", flush=True)
        cache = {"points": np.concatenate((cached["points"], np.concatenate(points))),
                 "descriptors": np.concatenate((cached["descriptors"], np.concatenate(desc))),
                 "shapes": np.concatenate((cached["shapes"], np.asarray(shapes))),
                 "offsets": np.concatenate((cached["offsets"], np.asarray(offsets[1:])+cached["offsets"][-1]))}
        del cached, points, desc
        print(f"Built candidate features after {time.monotonic()-started:.0f}s", flush=True)
        bits, tables = build_tables(cache)
        print(f"Built retrieval index after {time.monotonic()-started:.0f}s", flush=True)
        n_old, total = len(old), len(old)+len(candidates)
        source_ranges = {}
        for i, row in enumerate(candidates):
            start, _ = source_ranges.get(row["source"], (n_old+i, n_old+i))
            source_ranges[row["source"]] = (start, n_old+i+1)

        def features(i):
            a, b = cache["offsets"][i:i+2]
            return cache["points"][a:b], cache["descriptors"][a:b]

        old_hash = defaultdict(list)
        for i, row in enumerate(old):
            old_hash[row["sha256"]].append(i)
            for evidence in row["evidence"]:
                if evidence.get("sha256") and i not in old_hash[evidence["sha256"]]:
                    old_hash[evidence["sha256"]].append(i)
        candidate_hash = defaultdict(list)
        for i, row in enumerate(candidates):
            candidate_hash[row["sha256"]].append(i)

        def query(i):
            cv2.setRNGSeed(42)
            row, idx = candidates[i], n_old+i
            exact_old = old_hash.get(row["sha256"], [])
            exact_new = [j for j in candidate_hash[row["sha256"]] if j < i]
            registry = None
            if exact_old:
                j = exact_old[0]
                registry = {"index": j, "method": "sha256", "transform":
                            np.eye(3).tolist() if row["sha256"] == old[j]["sha256"] else None}
            links = [{"index": exact_new[0], "method": "sha256"}] if exact_new else []
            im = image_gray(idx)
            oriented = [(im, *features(idx), False)]
            flipped = cv2.flip(im, 1)
            oriented.append((flipped, *describe(flipped), True))
            rankings = [[], [], []]
            for image, p, d, flip in oriented:
                votes = votes_for(d, bits, tables, total)
                if not registry or registry["transform"] is None:
                    for j in top_indices(votes, 0, n_old, 8):
                        rankings[0].append((float(votes[j]), j, flip))
                for source, (start, end) in source_ranges.items():
                    kind = 1 if source == row["source"] else 2
                    if kind == 1 and links:
                        continue
                    for j in top_indices(votes, start, min(end, idx), 4):
                        rankings[kind].append((float(votes[j]), j, flip))
            for kind, ranking in enumerate(rankings):
                checked = set()
                for _, j, flip in sorted(ranking, reverse=True)[:24]:
                    if (j, flip) in checked:
                        continue
                    checked.add((j, flip))
                    image, p, d, _ = oriented[int(flip)]
                    proof = verify_alignment(p, d, image, *features(j), tuple(cache["shapes"][j]),
                                             lambda j=j: image_gray(j), flip)
                    if not strong(proof):
                        continue
                    if kind == 0:
                        registry = {"index": j, "method": "orb", **proof}
                    else:
                        links.append({"index": j-n_old, "method": "orb", **{k: v for k, v in proof.items() if k != "transform"}})
                    break
            result = {"candidate_index": i, "registry": registry, "candidate_links": links}
            if registry and registry["transform"]:
                projected = project_boxes(row["boxes"], np.asarray(registry["transform"]))
                result["agreement"] = agreement(projected or [], old[registry["index"]]["annotations"])
            return result

        checkpoint = args.output / "query_results.jsonl"
        results = []
        if checkpoint.exists():
            if not args.resume:
                raise ValueError("Checkpoint exists without --resume")
            with checkpoint.open("rb+") as stream:
                while True:
                    position = stream.tell()
                    line = stream.readline()
                    if not line:
                        break
                    if not line.endswith(b"\n"):
                        stream.seek(position)
                        stream.truncate()
                        break
                    result = json.loads(line)
                    if result["candidate_index"] != query_start + len(results):
                        raise ValueError("Checkpoint is not a candidate prefix")
                    results.append(result)
        if query_start + len(results) > stop:
            raise ValueError("Checkpoint exceeds candidate count")
        with checkpoint.open("a", encoding="utf8", newline="\n") as stream, ThreadPoolExecutor(args.workers) as pool:
            for result in pool.map(query, range(query_start + len(results), stop)):
                results.append(result)
                stream.write(json.dumps(result, separators=(",", ":")) + "\n")
                i = len(results)
                if i % 50 == 0 or query_start + i == stop:
                    stream.flush()
                if i % 500 == 0 or query_start + i == stop:
                    print(f"Matched {query_start+i}/{stop} in {time.monotonic()-started:.0f}s", flush=True)
        if shard:
            print(f"Completed query range {query_start}:{stop}", flush=True)
            return
        groups = Union(len(candidates))
        for result in results:
            for link in result["candidate_links"]:
                groups.join(result["candidate_index"], link["index"])
        report = summarize(old, candidates, results, groups, inventory, args.limit)
        report["runtime_seconds"] = round(time.monotonic()-started, 1)
        write_json(args.output / "summary.json", report)
        with (args.output / "matches.jsonl").open("w", encoding="utf8") as out:
            for row, result in zip(candidates, results):
                out.write(json.dumps({"source": row["source"], "member": row["member"], "sha256": row["sha256"],
                                      "boxes": row["boxes"], **result}, separators=(",", ":")) + "\n")
        write_sheets(args.output, old, candidates, results, raw_image, groups)
        print(json.dumps(report["totals"], indent=2), flush=True)
        if args.results:
            write_json(args.results / "summary.json", report)
            draw_charts(args.results, report)


def summarize(old, candidates, results, groups, inventory, limit):
    baseline = {r["image_id"]: {a["target"] for a in r["annotations"]
                 if a["target"] in CLASSES and a["source"] != "school_pseudo"} for r in old}
    before = Counter(c for labels in baseline.values() for c in labels)
    selected = defaultdict(lambda: defaultdict(set))
    for r in old:
        for a in r["annotations"]:
            if a["target"] in CLASSES and a["source"] != "school_pseudo":
                selected[a["source"]][a["target"]].add(r["image_id"])
    members = defaultdict(list)
    for i in range(len(candidates)):
        members[groups.root(i)].append(i)
    source_stats = {}
    for source, info in inventory.items():
        ids = [i for i, row in enumerate(candidates) if row["source"] == source]
        class_images, class_boxes, old_ids = Counter(), Counter(), set()
        areas = defaultdict(list)
        agreement_counts = defaultdict(Counter)
        swap = defaultdict(lambda: defaultdict(lambda: {"iou50": set(), "location": set()}))
        for i in ids:
            row, result = candidates[i], results[i]
            class_images.update({a["target"] for a in row["boxes"]})
            class_boxes.update(a["target"] for a in row["boxes"])
            for a in row["boxes"]:
                x, y, X, Y = a["box"]
                areas[a["target"]].append((X-x)*(Y-y))
            reg = result["registry"]
            if reg:
                old_ids.add(reg["index"])
                old_id = old[reg["index"]]["image_id"]
                for m in result.get("agreement", []):
                    c = m["target"]
                    agreement_counts[c]["paired_boxes"] += 1
                    key = (m["reference_source"], c)
                    if m["iou"] >= .5:
                        agreement_counts[c]["iou50_boxes"] += 1
                        swap[key[0]][c]["iou50"].add(old_id)
                    if m["containment"] >= .5:
                        swap[key[0]][c]["location"].add(old_id)
        roots = {groups.root(i) for i in ids}
        source_stats[source] = {**info, "active_positive_images": dict(class_images), "active_boxes": dict(class_boxes),
            "empty_active_images": sum(not candidates[i]["boxes"] for i in ids),
            "missing_label_files": sum(not candidates[i]["label_file"] for i in ids),
            "registry_linked_images": sum(results[i]["registry"] is not None for i in ids),
            "registry_families_linked": len(old_ids), "candidate_photo_groups": len(roots),
            "median_box_area": {c: round(float(np.median(v)), 4) for c, v in areas.items()},
            "agreement_with_selected": {c: dict(v) for c, v in agreement_counts.items()},
            "swap_coverage": {s: {c: {"selected_families": len(selected[s][c]),
                 "iou50_families": len(v["iou50"]), "location_families": len(v["location"])}
                 for c, v in cs.items()} for s, cs in swap.items()}}

    additions = Counter()
    incremental = {s: Counter() for s in ARCHIVES}
    novel_groups = linked_groups = 0
    order = {s: i for i, s in enumerate(ARCHIVES)}
    for indices in members.values():
        linked = {results[i]["registry"]["index"] for i in indices if results[i]["registry"]}
        if linked:
            linked_groups += 1
        else:
            novel_groups += 1
        known = {c for j in linked for c in baseline[old[j]["image_id"]]}
        for source in sorted({candidates[i]["source"] for i in indices}, key=order.get):
            labels = {a["target"] for i in indices if candidates[i]["source"] == source for a in candidates[i]["boxes"]}
            new = labels-known
            additions.update(new)
            incremental[source].update(new)
            known |= labels
    return {"mode": "pilot" if limit else "full", "baseline": dict(before), "potential_additions": dict(additions),
            "hypothetical_after": {c: before[c]+additions[c] for c in CLASSES},
            "incremental_in_source_order": {s: dict(v) for s, v in incremental.items()},
            "sources": source_stats, "totals": {"registry_families": len(old), "candidate_images": len(candidates),
                "candidate_photo_groups": len(members), "groups_linked_to_registry": linked_groups,
                "groups_without_verified_registry_link": novel_groups},
            "method": "Baseline uses selected source boxes across the full registry, excluding school pseudo-labels. "
                      "Potential additions group candidate images by strong ORB or SHA matches and count each finding "
                      "once per group. A group linked to a registry image adds only classes absent from its linked "
                      "registry families. Unmatched groups are provisional. Candidate order determines attribution. "
                      "Strong ORB requires correlation >= 0.95, >= 35 inliers and inlier fraction >= 0.5. "
                      "Swap coverage counts selected old-source families with at least one aligned same-class "
                      "box at IoU >= 0.5 or >= 50% smaller-box overlap. Geometry is only available for aligned links. "
                      "No source is replaced, and no split, training data or clinical labels are modified."}


def font(size):
    path = Path("C:/Windows/Fonts/segoeui.ttf")
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default()


def tile(raw, boxes, size=(300, 205)):
    with Image.open(io.BytesIO(raw)) as original:
        im = ImageOps.exif_transpose(original).convert("RGB")
    im.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, "#111827")
    ox, oy = (size[0]-im.width)//2, (size[1]-im.height)//2
    canvas.paste(im, (ox, oy))
    draw = ImageDraw.Draw(canvas)
    for a in boxes:
        if a["target"] not in CLASSES:
            continue
        x, y, X, Y = a["box"]
        draw.rectangle((ox+x*im.width, oy+y*im.height, ox+X*im.width, oy+Y*im.height),
                       outline=COLORS[CLASSES.index(a["target"])], width=2)
    return canvas


def write_sheets(output, old, candidates, results, raw_image, groups):
    sheet_dir = output / "sheets"
    sheet_dir.mkdir(exist_ok=True)
    small, title = font(12), font(18)
    for source in ARCHIVES:
        ids = [i for i, row in enumerate(candidates) if row["source"] == source]
        rank = lambda i: hashlib.sha256((source+"/"+candidates[i]["member"]).encode()).digest()
        ordered = sorted(ids, key=rank)
        selected, seen_groups = [], set()
        # Include every available class and both linked and unlinked examples.
        buckets = [[i for i in ordered if any(a["target"] == c for a in candidates[i]["boxes"])] for c in CLASSES]
        buckets += [[i for i in ordered if bool(results[i]["registry"]) == linked] for linked in (True, False)]
        for bucket in buckets:
            for i in bucket[:6]:
                if i not in selected and groups.root(i) not in seen_groups:
                    selected.append(i)
                    seen_groups.add(groups.root(i))
        for i in ordered:
            if len(selected) >= 48:
                break
            if groups.root(i) not in seen_groups:
                selected.append(i)
                seen_groups.add(groups.root(i))
        for page, subset in enumerate((selected[:24], selected[24:48]), 1):
            if not subset:
                continue
            sheet = Image.new("RGB", (1248, 45+6*245), "#1f2937")
            draw = ImageDraw.Draw(sheet)
            draw.text((12, 10), f"{source} | candidate annotations | page {page}", font=title, fill="white")
            for k, i in enumerate(subset):
                row = candidates[i]
                x, y = 12+(k%4)*309, 45+(k//4)*245
                sheet.paste(tile(raw_image(len(old)+i), row["boxes"]), (x, y))
                labels = ", ".join(sorted({a["target"] for a in row["boxes"]})) or "no active labels"
                draw.text((x, y+207), f"#{i} {'linked' if results[i]['registry'] else 'unlinked'} {labels[:28]}",
                          font=small, fill="white")
                draw.text((x, y+223), row["member"][-37:], font=small, fill="#cbd5e1")
            sheet.save(sheet_dir / f"{source}_{page}.jpg", quality=88)
        paired = [i for i in ordered if results[i].get("agreement") and results[i]["registry"]["transform"]][:8]
        if paired:
            sheet = Image.new("RGB", (1250, 45+4*265), "#1f2937")
            draw = ImageDraw.Draw(sheet)
            draw.text((12, 10), f"{source} | aligned candidate (left) and registry (right)", font=title, fill="white")
            for k, i in enumerate(paired):
                reg = results[i]["registry"]
                j = reg["index"]
                x, y = 12+(k%2)*620, 45+(k//2)*265
                sheet.paste(tile(raw_image(len(old)+i), candidates[i]["boxes"], (300, 220)), (x, y))
                sheet.paste(tile(raw_image(j), old[j]["annotations"], (300, 220)), (x+302, y))
                draw.text((x, y+222), f"#{i} | {reg['method']} | {old[j]['source'][:24]}", font=small, fill="white")
            sheet.save(sheet_dir / f"{source}_pairs.jpg", quality=88)


def draw_charts(output, report):
    output.mkdir(parents=True, exist_ok=True)
    f, small, heading = font(16), font(13), font(25)
    canvas = Image.new("RGB", (1200, 655), "#f8fafc")
    draw = ImageDraw.Draw(canvas)
    draw.text((25, 16), "Potential class balance after candidate deduplication", font=heading, fill="#0f172a")
    draw.text((25, 53), "Full registry photo families | source labels only | additions are provisional", font=f, fill="#475569")
    max_value = max(report["hypothetical_after"].values()) or 1
    left, width = 235, 850
    for i, c in enumerate(CLASSES):
        y = 100+i*68
        before, after = report["baseline"].get(c, 0), report["hypothetical_after"].get(c, 0)
        b, a = width*before/max_value, width*after/max_value
        draw.text((25, y+5), c.replace("_", " "), font=f, fill="#0f172a")
        draw.rectangle((left, y, left+b, y+19), fill="#64748b")
        draw.rectangle((left, y+23, left+b, y+42), fill="#64748b")
        if a > b:
            draw.rectangle((left+b, y+23, left+a, y+42), fill="#16a34a")
        draw.text((min(left+b+5, 1125), y), str(before), font=small, fill="#0f172a")
        draw.text((min(left+a+5, 1125), y+23), str(after), font=small, fill="#0f172a")
    draw.rectangle((25, 604, 43, 619), fill="#64748b")
    draw.text((50, 602), "Current selected families", font=small, fill="#334155")
    draw.rectangle((250, 604, 268, 619), fill="#16a34a")
    draw.text((275, 602), "Potential new class coverage", font=small, fill="#334155")
    canvas.save(output / "class_balance_before_after.png")

    canvas = Image.new("RGB", (1150, 510), "#f8fafc")
    draw = ImageDraw.Draw(canvas)
    draw.text((25, 16), "Candidate image overlap with the registry", font=heading, fill="#0f172a")
    draw.text((25, 53), "Image entries, including generated variants | strong matches only", font=f, fill="#475569")
    maximum = max(s["images_scanned"] for s in report["sources"].values()) or 1
    for i, (source, s) in enumerate(report["sources"].items()):
        y = 98+i*51
        total, linked = s["images_scanned"], s["registry_linked_images"]
        width = 780*total/maximum
        matched = 780*linked/maximum
        draw.text((25, y+4), source.replace("_", " "), font=f, fill="#0f172a")
        draw.rectangle((235, y, 235+width, y+24), fill="#94a3b8")
        draw.rectangle((235, y, 235+matched, y+24), fill="#2563eb")
        draw.text((245+width, y+3), f"{linked} / {total}", font=small, fill="#0f172a")
    draw.text((25, 474), "Blue = linked to existing registry. Grey = no verified link found.", font=small, fill="#334155")
    canvas.save(output / "registry_overlap.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=ROOT / "archives")
    parser.add_argument("--output", type=Path, default=Path("data/audits/roboflow_candidate_audit_v2"))
    parser.add_argument("--results", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, help="Deterministic pilot limit per source")
    parser.add_argument("--start", type=int, help="First candidate index for a query shard")
    parser.add_argument("--stop", type=int, help="Exclusive last candidate index for a query shard")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers and limit must be positive")
    if (args.output / "summary.json").exists():
        parser.error("output already contains a completed audit, choose a new directory")
    run(args)


if __name__ == "__main__":
    main()
