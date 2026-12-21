"""Build a deduplicated dental annotation index and provenance chart.

Downloaded annotations take precedence over school pseudo-labels. Original
source labels are retained even when a verified duplicate image is omitted.
Run --help for the separate, validated cleanup step.
"""

import argparse
import collections
import csv
import hashlib
import io
import json
import math
import os
import re
import zipfile
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

from audit_roboflow_detection import EXPORTS, parse_boxes
from audit_roboflow_lesi import Index, SUFFIXES

ROOT = Path("data")
RF = ROOT / "external/roboflow"
RESEARCH = ROOT / "external/research_candidates"
KAGGLE = ROOT / "external/kaggle_oral_diseases_annotated_v3"
DEFAULT_OUTPUT = ROOT / "curated/dental_registry_v1"
NEW = {key: RF / value for key, value in EXPORTS.items()}
YOLO = {
    "lesi": RF / "Lesi_Intraoral.v2i.yolov8.zip",
    "focused_calculus": RF / "Calculus_Dataset.v1i.yolov8.zip",
    "focused_discoloration": RF / "Tooth_Discoloration_Dataset.v1i.yolov8.zip",
    **NEW,
}
PRIORITY = {
    "kaggle": 0, "hibogi": 1, "lesi": 2, "gingivitisseg": 3,
    "ods": 4, "autooral": 5, "oraltrid": 6,
    "oral_diseases_2": 7, "dental_dataset": 8, "hypodontia": 9,
    "discoloration": 10, "focused_calculus": 11,
    "focused_discoloration": 12, "school_pseudo": 99,
}
TARGETS = ("calculus", "caries", "hypodontia", "mouth_ulcer",
           "tooth_discoloration", "gingivitis", "erythroplakia",
           "leukoplakia", "lichen_planus", "plaque")
ALIASES = {
    "calculus": "calculus", "caries": "caries", "hypodontia": "hypodontia",
    "hypodotia": "hypodontia", "missing tooth": "hypodontia", "missing teeth": "hypodontia",
    "ulcer": "mouth_ulcer", "mouth ulcer": "mouth_ulcer", "obu": "mouth_ulcer",
    "tooth discolation": "tooth_discoloration",
    "tooth discoloration": "tooth_discoloration",
    "gingivitis": "gingivitis", "erythroplakia": "erythroplakia",
    "leukoplakia": "leukoplakia", "olk": "leukoplakia",
    "lichen planus": "lichen_planus", "olp": "lichen_planus",
    "plaque": "plaque", "plaques": "plaque",
}

# Explicit choices for labels present in the Dental Dataset export. The
# combined calculus/stain label is an imperfect proxy for calculus. Keep its
# original spelling in provenance so the choice can be revisited.
POLICY_ALIASES = {
    "cariestooth decay": ("caries", "canonical_alias"),
    "cavity": ("caries", "canonical_alias"),
    "calculustooth stain": ("calculus", "combined_label_as_calculus"),
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical_class(name):
    text = " ".join(str(name).lower().replace("_", " ").replace("-", " ").split())
    if text in POLICY_ALIASES:
        return POLICY_ALIASES[text]
    target = ALIASES.get(text, "extra:" + text.replace(" ", "_"))
    basis = "canonical_alias" if text in {"missing tooth", "missing teeth"} else "source_mapping"
    return target, basis


def annotation(label, box, kind, ref):
    target, basis = canonical_class(label)
    x1, y1, x2, y2 = map(float, box)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None
    x1, y1, x2, y2 = max(0., x1), max(0., y1), min(1., x2), min(1., y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return {"target": target, "original_label": label, "box": [x1, y1, x2, y2],
            "kind": kind, "mapping": basis, "annotation_ref": ref}


def yolo_annotation(label, values, ref):
    x, y, w, h = values
    return annotation(label, (x - w / 2, y - h / 2, x + w / 2, y + h / 2),
                      "source_yolo", ref)


def mask_annotations(raw, label, ref, original_label=None):
    """Derive one box per foreground component from a binary source mask."""
    with Image.open(io.BytesIO(raw)) as image:
        pixels = np.asarray(image.convert("RGB")).max(axis=2)
        h, w = pixels.shape
    threshold = 0 if int(pixels.max()) <= 1 else 127
    binary = (pixels > threshold).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    minimum = max(4, round(w * h * .00001))
    result = []
    for x, y, bw, bh, area in stats[1:]:
        if area < minimum:
            continue
        a = annotation(label, (x / w, y / h, (x + bw) / w, (y + bh) / h), "source_mask", ref)
        if a:
            if original_label is not None:
                a["original_label"] = original_label
            result.append(a)
    return result


def load_sources(stack):
    """Open original sources and return readers, image references and records."""
    readers, locations, records = {}, {}, []

    def open_zip(source, path):
        archive = stack.enter_context(zipfile.ZipFile(path))
        readers[source] = archive.read
        locations[source] = {"type": "zip", "path": path.as_posix()}
        return archive

    def add(source, name, split, anns, **metadata):
        records.append({"source": source, "name": name, "split": split,
                        "annotations": [a for a in anns if a], **metadata})

    school = open_zip("school", ROOT / "dataset.zip")
    pseudo_path = ROOT / "annotations/school_teacher_full_v1/final/pseudo_labels.jsonl"
    pseudo = {r["relative_path"]: r for r in
              map(json.loads, pseudo_path.open(encoding="utf-8"))}
    for name in sorted(school.namelist()):
        if PurePosixPath(name).suffix.lower() not in SUFFIXES or not name.startswith("oral dataset/"):
            continue
        row, anns = pseudo.get(name), []
        if row:
            for p in row["proposals"]:
                x1, y1, x2, y2 = p["box"]
                anns.append(annotation(p["canonical_class"],
                    (x1 / row["width"], y1 / row["height"], x2 / row["width"], y2 / row["height"]),
                    "pseudo", pseudo_path.as_posix()))
        add("school", name, None, anns, folder_label=name.split("/")[1],
            annotation_source="school_pseudo")

    readers["kaggle"] = lambda name: (KAGGLE / name).read_bytes()
    locations["kaggle"] = {"type": "directory", "path": KAGGLE.as_posix()}
    for r in map(json.loads, (KAGGLE / "manifest.jsonl").open(encoding="utf-8")):
        ref = r["label"]
        anns = []
        labels = ("Caries", "Ulcer", "Tooth Discoloration", "Gingivitis")
        for line in (KAGGLE / ref).read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                fields = line.split()
                anns.append(yolo_annotation(labels[int(fields[0])], list(map(float, fields[1:])), ref))
        add("kaggle", r["image"], r["split"], anns)

    hibogi = open_zip("hibogi", ROOT / "external/hibogi/source_mirror.zip")
    for split in ("train", "valid", "test"):
        data = json.loads(hibogi.read(f"{split}/_annotations.coco.json"))
        cats = {c["id"]: c["name"] for c in data["categories"]}
        by_image = collections.defaultdict(list)
        for a in data["annotations"]:
            by_image[a["image_id"]].append(a)
        for image in sorted(data["images"], key=lambda i: i["file_name"]):
            anns = []
            for a in by_image[image["id"]]:
                grade = cats[a["category_id"]]
                x, y, w, h = a["bbox"]
                iw, ih = image["width"], image["height"]
                if grade in {"D1", "D2", "D3", "D4", "D5", "D6"}:
                    anns.append(annotation("Caries", (x / iw, y / ih, (x + w) / iw, (y + h) / ih),
                                           "source_coco", f"{split}/_annotations.coco.json#{a['id']}"))
                    if anns[-1]:
                        anns[-1]["original_grade"] = grade
            add("hibogi", f"{split}/{image['file_name']}", split, anns)

    research_archives = {
        "ods": RESEARCH / "ODS_dataset.zip", "autooral": RESEARCH / "Autooral.zip",
        "oraltrid": RESEARCH / "OralTriD.zip", "gingivitisseg": RESEARCH / "GingivitisSeg.zip",
    }
    for source, path in research_archives.items():
        open_zip(source, path)
    research_map = {
        "Calculus": "Calculus", "Caries": "Caries", "Plaques": "Plaque",
        "Herpes-like Aphthous Ulcers": "Ulcer", "Mild aphthous ulcers": "Ulcer",
        "Severe aphthous ulcers": "Ulcer", "OBU": "Ulcer",
        "OLK": "Leukoplakia", "OLP": "Lichen planus",
    }
    for r in map(json.loads, (RESEARCH / "audit/records.jsonl").open(encoding="utf-8")):
        source = r["source"].lower()
        labels = r["labels"] or ["unclassified"]
        anns = []
        if r["nonempty"] and r["size_matches"] and r["invalid_shapes"] in (None, 0):
            raw = readers[source](r["annotation"])
            if source == "oraltrid":
                data = json.loads(raw)
                w, h = r["size"]
                for shape in data["shapes"]:
                    pts = shape.get("points", [])
                    if shape.get("shape_type") != "polygon" or len(pts) < 3:
                        continue
                    xs, ys = zip(*pts)
                    label = research_map.get(labels[0], labels[0])
                    a = annotation(label, (min(xs) / w, min(ys) / h, max(xs) / w, max(ys) / h),
                                   "source_polygon", r["annotation"])
                    if a:
                        a["original_label"] = labels[0]
                        a["shape_label"] = shape.get("label")
                        anns.append(a)
            elif len(labels) == 1:
                anns.extend(mask_annotations(raw, research_map.get(labels[0], labels[0]),
                                             r["annotation"], labels[0]))
        add(source, r["image"], r["split"], anns, source_labels=labels)

    for r in map(json.loads, (RESEARCH / "balance/gingivitis_records.jsonl").open(encoding="utf-8")):
        anns = []
        if r["nonempty"] and r["size_matches"]:
            anns.extend(mask_annotations(readers["gingivitisseg"](r["annotation"]),
                                         "Gingivitis", r["annotation"]))
        add("gingivitisseg", r["image"], r["split"], anns)

    for source, path in YOLO.items():
        archive = open_zip(source, path)
        config = yaml.safe_load(archive.read("data.yaml"))
        labels = config["names"]
        if isinstance(labels, dict):
            labels = [labels[i] for i in range(len(labels))]
        names = set(archive.namelist())
        images = sorted(n for n in names if "/images/" in n and PurePosixPath(n).suffix.lower() in SUFFIXES)
        for name in images:
            ref = str(PurePosixPath(name.replace("/images/", "/labels/")).with_suffix(".txt"))
            anns = []
            if ref in names:
                boxes, invalid = parse_boxes(archive.read(ref).decode("utf-8-sig"), len(labels))
                for c, x, y, w, h in boxes:
                    anns.append(yolo_annotation(labels[c], (x, y, w, h), ref))
            add(source, name, name.split("/")[0], anns, annotation_ref=ref)
    return readers, locations, records


IDENTITY = np.eye(3, dtype=np.float64)
TRANSFORMS = {
    None: IDENTITY,
    Image.Transpose.FLIP_LEFT_RIGHT: np.array([[-1, 0, 1], [0, 1, 0], [0, 0, 1]]),
    Image.Transpose.FLIP_TOP_BOTTOM: np.array([[1, 0, 0], [0, -1, 1], [0, 0, 1]]),
    Image.Transpose.ROTATE_90: np.array([[0, 1, 0], [-1, 0, 1], [0, 0, 1]]),
    Image.Transpose.ROTATE_180: np.array([[-1, 0, 1], [0, -1, 1], [0, 0, 1]]),
    Image.Transpose.ROTATE_270: np.array([[0, -1, 1], [1, 0, 0], [0, 0, 1]]),
    Image.Transpose.TRANSPOSE: np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]]),
    Image.Transpose.TRANSVERSE: np.array([[0, -1, 1], [-1, 0, 1], [0, 0, 1]]),
}


def gray_preview(raw, transform=None, size=384):
    with Image.open(io.BytesIO(raw)) as image:
        if image.getexif().get(274, 1) != 1:
            return None
        image.draft("RGB", (size, size))
        if transform is not None:
            image = image.transpose(transform)
        return np.asarray(image.convert("L").resize((size, size), Image.Resampling.LANCZOS))


def correlation(a, b):
    a, b = a.astype(np.float32).ravel(), b.astype(np.float32).ravel()
    a, b = a - a.mean(), b - b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 1e-6 else 0.


def verified_transform(raw, reference, transform):
    """Return a conservative normalized source-to-reference homography."""
    a, b = gray_preview(raw, transform), gray_preview(reference)
    if a is None or b is None or min(float(a.std()), float(b.std())) < 12:
        return None
    if correlation(a, b) >= .985:
        edge_a = cv2.Laplacian(a, cv2.CV_32F)
        edge_b = cv2.Laplacian(b, cv2.CV_32F)
        if correlation(edge_a, edge_b) >= .95:
            return TRANSFORMS[transform].astype(np.float64), {"method": "aligned", "correlation": correlation(a, b)}
    sift = cv2.SIFT_create(nfeatures=800)
    ka, da = sift.detectAndCompute(a, None)
    kb, db = sift.detectAndCompute(b, None)
    if da is None or db is None or len(db) < 2:
        return None
    matches = [m for pair in cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
               if len(pair) == 2 for m, n in [pair] if m.distance < .72 * n.distance]
    if len(matches) < 35:
        return None
    pa = np.float32([ka[m.queryIdx].pt for m in matches])
    pb = np.float32([kb[m.trainIdx].pt for m in matches])
    h, mask = cv2.findHomography(pa, pb, cv2.RANSAC, 2.5)
    if h is None or mask is None or not np.isfinite(h).all():
        return None
    keep = mask.ravel().astype(bool)
    if keep.sum() < 30 or keep.mean() < .65:
        return None
    size = a.shape[0]
    def coverage(points):
        return cv2.contourArea(cv2.convexHull(points)) / (size * size)
    if min(coverage(pa[keep]), coverage(pb[keep])) < .12:
        return None
    try:
        inverse = np.linalg.inv(h)
    except np.linalg.LinAlgError:
        return None
    mask_a = cv2.warpPerspective(np.ones_like(a), h, (size, size))
    mask_b = cv2.warpPerspective(np.ones_like(b), inverse, (size, size))
    if min(float(mask_a.mean()), float(mask_b.mean())) < .92:
        return None
    warped = cv2.warpPerspective(a, h, (size, size))
    valid = cv2.erode(mask_a, np.ones((5, 5), np.uint8)).astype(bool)
    corr = correlation(warped[valid], b[valid])
    if corr < .96:
        return None
    scale = np.diag([size - 1, size - 1, 1.])
    normalized = np.linalg.inv(scale) @ h @ scale @ TRANSFORMS[transform]
    normalized /= normalized[2, 2]
    return normalized, {"method": "sift_homography", "correlation": corr,
                        "inliers": int(keep.sum()), "overlap": float(min(mask_a.mean(), mask_b.mean()))}


def project_boxes(annotations, transform):
    """Project boxes into the retained image, rejecting substantial clipping."""
    projected = []
    for a in annotations:
        x1, y1, x2, y2 = a["box"]
        corners = np.float32([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]])
        points = cv2.perspectiveTransform(corners, transform)[0]
        if not np.isfinite(points).all():
            return None
        lo, hi = points.min(axis=0), points.max(axis=0)
        area = float(np.prod(hi - lo))
        clipped_lo, clipped_hi = np.maximum(lo, 0), np.minimum(hi, 1)
        clipped_area = float(np.prod(np.maximum(clipped_hi - clipped_lo, 0)))
        if area <= 0 or clipped_area / area < .95:
            return None
        projected.append({**a, "box": [float(clipped_lo[0]), float(clipped_lo[1]),
                                       float(clipped_hi[0]), float(clipped_hi[1])]})
    return projected


def select_annotations(evidence):
    """Prefer one downloaded source per class and use pseudo only as fallback."""
    has_source = any(e["source"] != "school" and e["projected"] for e in evidence)
    chosen = {}
    for e in evidence:
        source = "school_pseudo" if e["source"] == "school" else e["source"]
        if source == "school_pseudo" and has_source:
            continue
        by_class = collections.defaultdict(list)
        for a in e["projected"]:
            by_class[a["target"]].append(a)
        for target, boxes in by_class.items():
            rank = (PRIORITY[source], e["name"])
            if target not in chosen or rank < chosen[target][0]:
                chosen[target] = (rank, source, e["name"], boxes)
    return [{"source": source, "source_image": name, **a}
            for target, (_, source, name, boxes) in sorted(chosen.items()) for a in boxes]


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")


def is_image(name):
    return "/images/" in name and PurePosixPath(name).suffix.lower() in SUFFIXES


def build(output, limit=None, exact_only=False):
    if (output / "complete.json").exists():
        raise FileExistsError(f"Completed registry already exists at {output}")
    output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    with ExitStack() as stack:
        readers, locations, records = load_sources(stack)
        if limit:
            counts = collections.Counter()
            records = [r for r in records if (counts.update([r["source"]]) or counts[r["source"]] <= limit)]
        index, by_hash, groups, members = Index(), {}, {}, []
        image_zip = stack.enter_context(zipfile.ZipFile(output / "images.zip.tmp", "w", zipfile.ZIP_STORED))
        meta_zip = stack.enter_context(zipfile.ZipFile(output / "source_metadata.zip.tmp", "w", zipfile.ZIP_DEFLATED))
        inventory = {}
        for source, path in NEW.items():
            archive = stack.enter_context(zipfile.ZipFile(path))
            inventory[source] = {"path": path.as_posix(), "sha256": file_sha(path),
                                 "image_members": 0, "metadata_members": 0}
            seen_names = set()
            for name in archive.namelist():
                if name.endswith("/"):
                    continue
                if name in seen_names:
                    versions = [i for i in archive.infolist() if i.filename == name]
                    if len({(i.CRC, i.file_size) for i in versions}) != 1:
                        raise ValueError(f"Conflicting duplicate ZIP member: {source}/{name}")
                    continue
                seen_names.add(name)
                if is_image(name):
                    inventory[source]["image_members"] += 1
                else:
                    meta_zip.writestr(f"{source}/{name}", archive.read(name))
                    inventory[source]["metadata_members"] += 1
        print(f"Processing {len(records)} source images", flush=True)
        for number, r in enumerate(records, 1):
            source, name = r["source"], r["name"]
            raw = readers[source](name)
            digest = sha(raw)
            match, projected = None, None
            if digest in by_hash:
                group_id, h = by_hash[digest]
                projected = project_boxes(r["annotations"], h)
                if projected is not None:
                    match = (group_id, h, {"method": "sha256"})
            if match is None and not exact_only:
                candidates = index.candidates(raw)
                for _, _, group_id, transform in candidates[:6]:
                    group = groups[group_id]
                    reference = readers[group["source"]](group["name"])
                    fitted = verified_transform(raw, reference, transform)
                    if fitted is None:
                        continue
                    h, proof = fitted
                    projected = project_boxes(r["annotations"], h)
                    if projected is not None:
                        match = (group_id, h, proof)
                        break
            if match is None:
                group_id, h = "img_" + digest, IDENTITY.copy()
                if group_id in groups:
                    raise RuntimeError(f"Unresolved identical image {digest}")
                proof = {"method": "unique"}
                projected = project_boxes(r["annotations"], h)
                if source in NEW:
                    suffix = PurePosixPath(name).suffix.lower()
                    member = f"images/{digest}{suffix}"
                    image_zip.writestr(member, raw)
                    image_ref = {"type": "zip", "path": (output / "images.zip").as_posix(),
                                 "member": member}
                else:
                    image_ref = {**locations[source], "member": name}
                groups[group_id] = {"image_id": group_id, "sha256": digest, "source": source,
                                    "name": name, "image_ref": image_ref, "evidence": []}
                index.add("group", group_id, raw)
            else:
                group_id, h, proof = match
            by_hash[digest] = (group_id, h)
            evidence = {"source": source, "name": name, "split": r["split"],
                        "sha256": digest, "original": r["annotations"], "projected": projected,
                        "to_canonical": h.tolist(), "match": proof}
            for key in ("folder_label", "source_labels", "annotation_ref"):
                if key in r:
                    evidence[key] = r[key]
            groups[group_id]["evidence"].append(evidence)
            if source in NEW:
                members.append({"source": source, "name": name, "sha256": digest, "image_id": group_id,
                                "match": proof, "to_canonical": h.tolist()})
            if number % 1000 == 0:
                print(f"{number}/{len(records)} images, {len(groups)} retained", flush=True)
        rows = list(groups.values())
        for row in rows:
            row["annotations"] = select_annotations(row["evidence"])
            folders = {e["folder_label"].lower() for e in row["evidence"] if "folder_label" in e}
            row["school_normal_label_only"] = (folders == {"normal"} and
                not any(e["projected"] and e["source"] != "school" for e in row["evidence"]))
        write_jsonl(output / "manifest.jsonl.tmp", rows)
        write_jsonl(output / "source_members.jsonl.tmp", members)
    for name in ("images.zip", "source_metadata.zip", "manifest.jsonl", "source_members.jsonl"):
        os.replace(output / (name + ".tmp"), output / name)
    write_json(output / "sources.json", inventory)
    summary = summarize(rows, output, publish_chart=not limit)
    write_json(output / "complete.json", {"schema": 1, "limited": bool(limit), "exact_only": exact_only,
                                         "summary": summary})
    print(json.dumps(summary, indent=2))


COLORS = {
    "kaggle": "#2563eb", "hibogi": "#0f766e", "lesi": "#7c3aed",
    "gingivitisseg": "#db2777", "ods": "#b45309", "autooral": "#be123c",
    "oraltrid": "#9333ea", "oral_diseases_2": "#0284c7",
    "dental_dataset": "#15803d", "hypodontia": "#a16207",
    "discoloration": "#c2410c", "focused_calculus": "#4d7c0f",
    "focused_discoloration": "#6d28d9", "school_pseudo": "#64748b",
    "school_label": "#334155",
}
SOURCE_NAMES = {
    "kaggle": "Kaggle Oral Diseases", "hibogi": "HI BOGI",
    "lesi": "Lesi Intraoral", "gingivitisseg": "GingivitisSeg",
    "ods": "ODS", "autooral": "Autooral", "oraltrid": "OralTriD",
    "oral_diseases_2": "Oral Diseases 2", "dental_dataset": "Dental Dataset",
    "hypodontia": "Hypodontia export", "discoloration": "Tooth Discoloritation",
    "focused_calculus": "Focused calculus", "focused_discoloration": "Focused discoloration",
    "school_pseudo": "School teacher (pseudo)", "school_label": "School folder label",
}
TARGET_NAMES = {
    "calculus": "Calculus", "caries": "Caries", "hypodontia": "Hypodontia / missing tooth",
    "mouth_ulcer": "Mouth ulcer", "tooth_discoloration": "Tooth discoloration",
    "gingivitis": "Gingivitis", "erythroplakia": "Erythroplakia",
    "leukoplakia": "Leukoplakia", "lichen_planus": "Lichen planus", "plaque": "Plaque",
}


def save_chart(path, counts):
    """Write a self-contained SVG with a source legend and counting notes."""
    from xml.sax.saxutils import escape

    sources = [s for s in COLORS if any(v.get(s, 0) for v in counts.values())]
    maximum = max((sum(counts.get(t, {}).values()) for t in TARGETS), default=1) or 1
    step = max(1, math.ceil(maximum / 5 / 100) * 100)
    upper = math.ceil(maximum / step) * step
    width, left, plot, top, row = 1280, 310, 820, 128, 48
    bottom = top + len(TARGETS) * row
    legend_top = bottom + 126
    height = legend_top + 52 + math.ceil(len(sources) / 3) * 32 + 92
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             f'<rect width="{width}" height="{height}" fill="#fff"/>',
             '<g font-family="Arial, sans-serif" fill="#172033">',
             '<text x="24" y="36" font-size="25" font-weight="bold">ToothPic annotation balance</text>',
             '<text x="24" y="62" font-size="15">Unique retained image families per finding, selected source per class</text>',
             '<text x="24" y="85" font-size="13" fill="#475569">All source splits combined. Counts can overlap across findings. Source annotations take priority over teacher proposals.</text>']
    for tick in range(0, upper + 1, step):
        x = left + plot * tick / upper
        parts.append(f'<path d="M{x:.1f} {top - 20} V{bottom}" stroke="#e2e8f0"/>')
        parts.append(f'<text x="{x:.1f}" y="{top - 26}" font-size="12" text-anchor="middle">{tick:,}</text>')
    for i, target in enumerate(TARGETS):
        y = top + i * row
        parts.append(f'<text x="24" y="{y + 22}" font-size="16">{escape(TARGET_NAMES[target])}</text>')
        x = float(left)
        for source in sources:
            value = counts.get(target, {}).get(source, 0)
            if not value:
                continue
            length = plot * value / upper
            parts.append(f'<rect x="{x:.2f}" y="{y}" width="{length:.2f}" height="30" fill="{COLORS[source]}">'
                         f'<title>{escape(SOURCE_NAMES[source])}: {value:,}</title></rect>')
            x += length
        parts.append(f'<text x="{x + 7:.1f}" y="{y + 21}" font-size="15" font-weight="bold">'
                     f'{sum(counts.get(target, {}).values()):,}</text>')
    normal = sum(counts.get("normal_label_only", {}).values())
    parts.append(f'<text x="24" y="{bottom + 30}" font-size="16" font-weight="bold">Normal folder label only: {normal:,}</text>')
    parts.append(f'<text x="24" y="{bottom + 53}" font-size="13" fill="#475569">Image-level school labels without downloaded positive boxes. No spatial normal labels are inferred.</text>')
    parts.append(f'<text x="24" y="{bottom + 89}" font-size="17" font-weight="bold">Source legend</text>')
    for i, source in enumerate(sources):
        x, y = 24 + (i % 3) * 410, legend_top + 16 + (i // 3) * 32
        parts.append(f'<rect x="{x}" y="{y - 14}" width="18" height="18" rx="2" fill="{COLORS[source]}"/>')
        parts.append(f'<text x="{x + 26}" y="{y}" font-size="14">{escape(SOURCE_NAMES[source])}</text>')
    parts.append(f'<text x="24" y="{height - 43}" font-size="13" fill="#475569">Hypodontia and missing tooth share one detection class. Original source labels remain in the registry.</text>')
    parts.append(f'<text x="24" y="{height - 22}" font-size="13" fill="#475569">Counts describe candidate supervision, not patient-safe splits or model accuracy. See the registry provenance document.</text>')
    parts.append("</g></svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    svg = "\n".join(parts) + "\n"
    path.write_text(svg, encoding="utf-8")
    render_chart_png(path.with_suffix(".png"), svg)


def render_chart_png(path, svg):
    """Render the chart's simple SVG elements for inline viewing."""
    import xml.etree.ElementTree as ET

    root = ET.fromstring(svg)
    width, height = int(root.attrib["width"]), int(root.attrib["height"])
    scale = 2
    canvas = Image.new("RGB", (width * scale, height * scale), "white")
    draw = ImageDraw.Draw(canvas)

    @lru_cache(maxsize=64)
    def font(size, bold):
        names = ("arialbd.ttf", "DejaVuSans-Bold.ttf") if bold else ("arial.ttf", "DejaVuSans.ttf")
        for name in names:
            try:
                return ImageFont.truetype(name, size * scale)
            except OSError:
                pass
        return ImageFont.load_default()

    for item in root.iter():
        tag, a = item.tag.rsplit("}", 1)[-1], item.attrib
        if tag == "rect":
            x, y = float(a.get("x", 0)), float(a.get("y", 0))
            w, h = float(a["width"]), float(a["height"])
            if w and h:
                draw.rectangle(tuple(round(v * scale) for v in (x, y, x + w, y + h)),
                               fill=a.get("fill", "#172033"))
        elif tag == "path":
            match = re.fullmatch(r"M([\d.]+) ([\d.]+) V([\d.]+)", a["d"])
            if match:
                x, y, end = map(float, match.groups())
                draw.line(tuple(round(v * scale) for v in (x, y, x, end)), fill=a["stroke"], width=scale)
        elif tag == "text" and item.text:
            x, y = float(a["x"]), float(a["y"])
            anchor = "ms" if a.get("text-anchor") == "middle" else "ls"
            draw.text((round(x * scale), round(y * scale)), item.text,
                      font=font(int(a["font-size"]), a.get("font-weight") == "bold"),
                      fill=a.get("fill", "#172033"), anchor=anchor)
    canvas.resize((width, height), Image.Resampling.LANCZOS).save(path, optimize=True)


def summarize(rows, output, publish_chart=True):
    counts = collections.defaultdict(collections.Counter)
    raw = collections.Counter()
    matches = collections.Counter()
    alias_families = 0
    family_count = 0
    for row in rows:
        family_count += 1
        for e in row["evidence"]:
            raw[e["source"]] += 1
            matches[e["match"]["method"]] += 1
        seen = set()
        for a in row["annotations"]:
            key = a["target"], a["source"]
            if key not in seen:
                counts[key[0]][key[1]] += 1
                seen.add(key)
        if any(a["target"] == "hypodontia" and a["mapping"] == "canonical_alias"
               for a in row["annotations"]):
            alias_families += 1
        if row["school_normal_label_only"]:
            counts["normal_label_only"]["school_label"] += 1
    result = {"retained_image_families": family_count, "source_images": dict(raw),
              "match_methods": dict(matches), "selected_hypodontia_missing_tooth_alias_families": alias_families,
              "selected_by_target_and_source": {k: dict(v) for k, v in sorted(counts.items())},
              "selected_totals": {k: sum(v.values()) for k, v in sorted(counts.items())}}
    write_json(output / "summary.json", result)
    with (output / "balance.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["target", "source", "image_families"])
        for target, values in sorted(counts.items()):
            for source, count in sorted(values.items()):
                writer.writerow([target, source, count])
    save_chart(output / "balance.svg", counts)
    if publish_chart:
        save_chart(Path("docs/figures/dental_registry_balance.svg"), counts)
    return result


def cleanup_originals(output):
    """Remove only the four replaced exports after verifying their contents."""
    complete = json.loads((output / "complete.json").read_text(encoding="utf-8"))
    if complete["limited"]:
        raise ValueError("A limited run cannot replace original exports")
    inventory = json.loads((output / "sources.json").read_text(encoding="utf-8"))
    members = {(r["source"], r["name"]): r for r in map(json.loads,
               (output / "source_members.jsonl").open(encoding="utf-8"))}
    groups = {r["image_id"]: r for r in map(json.loads, (output / "manifest.jsonl").open(encoding="utf-8"))}
    workspace = Path.cwd().resolve()
    with ExitStack() as stack:
        metadata = stack.enter_context(zipfile.ZipFile(output / "source_metadata.zip"))
        packed = stack.enter_context(zipfile.ZipFile(output / "images.zip"))
        if metadata.testzip() or packed.testzip():
            raise ValueError("A replacement archive failed CRC validation")
        archives = {}

        def read_reference(ref):
            path = Path(ref["path"])
            if ref["type"] == "directory":
                return (path / ref["member"]).read_bytes()
            if path.resolve() == (output / "images.zip").resolve():
                return packed.read(ref["member"])
            if path not in archives:
                archives[path] = stack.enter_context(zipfile.ZipFile(path))
            return archives[path].read(ref["member"])

        checked_groups, total_images, total_metadata = set(), 0, 0
        for source, path in NEW.items():
            resolved = path.resolve()
            if path.is_symlink() or workspace not in resolved.parents or not path.is_file():
                raise ValueError(f"Unsafe or missing source: {path}")
            if file_sha(path) != inventory[source]["sha256"]:
                raise ValueError(f"Source archive changed: {path}")
            images = labels = 0
            with zipfile.ZipFile(path) as archive:
                for name in dict.fromkeys(archive.namelist()):
                    if name.endswith("/"):
                        continue
                    raw = archive.read(name)
                    if not is_image(name):
                        if sha(metadata.read(f"{source}/{name}")) != sha(raw):
                            raise ValueError(f"Metadata mismatch: {source}/{name}")
                        labels += 1
                        continue
                    member = members.get((source, name))
                    if not member or member["sha256"] != sha(raw):
                        raise ValueError(f"Missing image provenance: {source}/{name}")
                    group = groups[member["image_id"]]
                    evidence = next((e for e in group["evidence"] if e["source"] == source
                                     and e["name"] == name and e["sha256"] == member["sha256"]), None)
                    if not evidence or evidence["match"]["method"] not in (
                            "unique", "sha256", "aligned", "sift_homography"):
                        raise ValueError(f"Missing match evidence: {source}/{name}")
                    if group["image_id"] not in checked_groups:
                        if sha(read_reference(group["image_ref"])) != group["sha256"]:
                            raise ValueError(f"Retained image mismatch: {group['image_id']}")
                        checked_groups.add(group["image_id"])
                    images += 1
            if images != inventory[source]["image_members"] or labels != inventory[source]["metadata_members"]:
                raise ValueError(f"Member count mismatch: {source}")
            total_images += images
            total_metadata += labels
    # All replacements are validated before any original is removed.
    removed = []
    for source, path in NEW.items():
        size = path.stat().st_size
        path.unlink()
        removed.append({"path": path.as_posix(), "bytes": size, "sha256": inventory[source]["sha256"]})
    report = {"removed": removed, "removed_bytes": sum(r["bytes"] for r in removed),
              "verified_source_images": total_images, "verified_metadata_members": total_metadata,
              "verified_retained_images": len(checked_groups)}
    write_json(output / "cleanup.json", report)
    print(json.dumps(report, indent=2))


def refresh_mask_boxes(output):
    """Update mask-derived boxes and source mappings without rematching images."""
    complete = json.loads((output / "complete.json").read_text(encoding="utf-8"))
    if complete["limited"]:
        raise ValueError("Refresh the full registry")
    rows = list(map(json.loads, (output / "manifest.jsonl").open(encoding="utf-8")))
    updated = fallback = 0
    with ExitStack() as stack:
        archives = {
            "ods": stack.enter_context(zipfile.ZipFile(RESEARCH / "ODS_dataset.zip")),
            "autooral": stack.enter_context(zipfile.ZipFile(RESEARCH / "Autooral.zip")),
            "gingivitisseg": stack.enter_context(zipfile.ZipFile(RESEARCH / "GingivitisSeg.zip")),
        }
        for row in rows:
            for e in row["evidence"]:
                old = e["original"]
                if e["source"] == "oraltrid" and old:
                    for a in old:
                        target, basis = canonical_class(a["original_label"])
                        a["target"], a["mapping"] = target, basis
                    e["projected"] = project_boxes(old, np.asarray(e["to_canonical"]))
                    if e["projected"] is None:
                        raise ValueError("Previously valid OralTriD projection failed")
                    continue
                if not old or old[0]["kind"] != "source_mask":
                    continue
                first = old[0]
                label = first["target"] if first["target"] in TARGETS else first["original_label"]
                boxes = mask_annotations(archives[e["source"]].read(first["annotation_ref"]),
                                         label, first["annotation_ref"], first["original_label"])
                projected = project_boxes(boxes, np.asarray(e["to_canonical"]))
                if projected is None:
                    fallback += 1
                    continue
                e["original"], e["projected"] = boxes, projected
                updated += 1
            row["annotations"] = select_annotations(row["evidence"])
            folders = {e["folder_label"].lower() for e in row["evidence"] if "folder_label" in e}
            row["school_normal_label_only"] = (folders == {"normal"} and not any(
                e["projected"] and e["source"] != "school" for e in row["evidence"]))
    write_jsonl(output / "manifest.jsonl.tmp", rows)
    os.replace(output / "manifest.jsonl.tmp", output / "manifest.jsonl")
    summary = summarize(rows, output)
    complete["summary"] = summary
    complete["mask_components"] = {"updated": updated, "fallback": fallback}
    write_json(output / "complete.json", complete)
    print(json.dumps(complete["mask_components"], indent=2))


def refresh_source_mappings(output):
    """Refresh OralTriD class mappings without processing masks again."""
    complete = json.loads((output / "complete.json").read_text(encoding="utf-8"))
    if complete["limited"]:
        raise ValueError("Refresh the full registry")
    rows = list(map(json.loads, (output / "manifest.jsonl").open(encoding="utf-8")))
    for row in rows:
        for e in row["evidence"]:
            if e["source"] != "oraltrid":
                continue
            for a in e["original"]:
                a["target"], a["mapping"] = canonical_class(a["original_label"])
            e["projected"] = project_boxes(e["original"], np.asarray(e["to_canonical"]))
            if e["projected"] is None:
                raise ValueError("Previously valid OralTriD projection failed")
        row["annotations"] = select_annotations(row["evidence"])
    write_jsonl(output / "manifest.jsonl.tmp", rows)
    os.replace(output / "manifest.jsonl.tmp", output / "manifest.jsonl")
    complete["summary"] = summarize(rows, output)
    write_json(output / "complete.json", complete)
    print("Refreshed OralTriD mappings")


def refresh_canonical_aliases(output):
    """Apply the shared hypodontia and missing-tooth class without rematching images."""
    complete = json.loads((output / "complete.json").read_text(encoding="utf-8"))
    if complete["limited"]:
        raise ValueError("Refresh the full registry")

    def updated_rows():
        with (output / "manifest.jsonl").open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                for evidence in row["evidence"]:
                    for key in ("original", "projected"):
                        for box in evidence[key]:
                            if box["mapping"] == "missing_tooth_proxy":
                                box["mapping"] = "canonical_alias"
                row["annotations"] = select_annotations(row["evidence"])
                yield row

    temporary = output / "manifest.jsonl.tmp"
    write_jsonl(temporary, updated_rows())
    os.replace(temporary, output / "manifest.jsonl")
    with (output / "manifest.jsonl").open(encoding="utf-8") as stream:
        complete["summary"] = summarize(map(json.loads, stream), output)
    write_json(output / "complete.json", complete)
    print("Refreshed canonical hypodontia mappings and selection")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit-per-source", type=int, help="Smoke test only. Cannot clean originals.")
    parser.add_argument("--exact-only", action="store_true", help="Skip visual duplicate matching")
    parser.add_argument("--clean-originals", action="store_true",
                        help="Validate replacements and delete the four original Roboflow exports")
    parser.add_argument("--refresh-mask-boxes", action="store_true",
                        help="Update mask boxes to connected components in an existing registry")
    parser.add_argument("--refresh-mappings-only", action="store_true",
                        help="Refresh OralTriD source class mappings")
    parser.add_argument("--refresh-canonical-aliases", action="store_true",
                        help="Unify missing-tooth and hypodontia selection in an existing registry")
    args = parser.parse_args()
    if args.limit_per_source is not None and args.limit_per_source < 1:
        parser.error("--limit-per-source must be positive")
    if args.clean_originals or args.refresh_mask_boxes or args.refresh_mappings_only or args.refresh_canonical_aliases:
        if args.limit_per_source or args.exact_only or sum(
                (args.clean_originals, args.refresh_mask_boxes, args.refresh_mappings_only,
                 args.refresh_canonical_aliases)) > 1:
            parser.error("Cleanup cannot be combined with build options")
        if args.clean_originals:
            cleanup_originals(args.output)
        elif args.refresh_mappings_only:
            refresh_source_mappings(args.output)
        elif args.refresh_canonical_aliases:
            refresh_canonical_aliases(args.output)
        else:
            refresh_mask_boxes(args.output)
    else:
        build(args.output, args.limit_per_source, args.exact_only)


if __name__ == "__main__":
    main()
