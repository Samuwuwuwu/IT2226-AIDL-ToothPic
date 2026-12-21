"""Measure local dental image quality signals and build exploratory charts and sheets.

This audit never changes images, annotations or splits. Run from the repository root.
Only distinct byte hashes with an accessible source are measured. The registry's
existing photo-family links are retained as candidate provenance.
"""

import argparse
import hashlib
import html
import json
import math
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from aidl_ml.datasets.manifest import ImageStore

REGISTRY = Path("data/curated/dental_registry_v1/manifest.jsonl")
FAMILIES = Path("data/audits/dental_photo_families_v1/families.jsonl")
DEFAULT_OUTPUT = Path("data/audits/dental_pixel_quality_v1")
SOURCES = {
    "school": ("zip", "data/dataset.zip"),
    "hibogi": ("zip", "data/external/hibogi/source_mirror.zip"),
    "kaggle": ("directory", "data/external/kaggle_oral_diseases_annotated_v3"),
    "ods": ("zip", "data/external/research_candidates/ODS_dataset.zip"),
    "autooral": ("zip", "data/external/research_candidates/Autooral.zip"),
    "oraltrid": ("zip", "data/external/research_candidates/OralTriD.zip"),
    "gingivitisseg": ("zip", "data/external/research_candidates/GingivitisSeg.zip"),
    "lesi": ("zip", "data/external/roboflow/Lesi_Intraoral.v2i.yolov8.zip"),
    "focused_calculus": ("zip", "data/external/roboflow/Calculus_Dataset.v1i.yolov8.zip"),
    "focused_discoloration": ("zip", "data/external/roboflow/Tooth_Discoloration_Dataset.v1i.yolov8.zip"),
    "oral_diseases_2": ("zip", "data/external/roboflow/Oral_Diseases_2.v1.yolov8.zip"),
    "hypodontia": ("zip", "data/external/roboflow/Hypodontia.v1.yolov8.zip"),
    "discoloration": ("zip", "data/external/roboflow/Tooth_Discoloritation.v1.yolov8.zip"),
    "dental_dataset": ("zip", "data/external/roboflow/Dental_Dataset.v1.yolov8.zip"),
}

# Label, fixed histogram range (None means observed range), logarithmic display.
METRICS = {
    "brightness_mean": ("Mean brightness", (0, 255), False),
    "dark_fraction": ("Dark pixels", (0, 1), False),
    "white_fraction": ("White clipped pixels", (0, 1), False),
    "channel_clip_fraction": ("Any RGB channel clipped", (0, 1), False),
    "saturation_mean": ("Mean saturation", (0, 1), False),
    "high_saturation_fraction": ("High saturation pixels", (0, 1), False),
    "sharpness_laplacian": ("Sharpness: Laplacian variance", None, True),
    "gray_std": ("Brightness variation", (0, 128), False),
    "entropy_bits": ("Gray entropy (bits)", (0, 8), False),
    "grid_excess": ("8px grid edge excess", None, False),
    "min_side": ("Shortest side (pixels)", None, True),
}

# Sensitivity sweeps are exploratory. None of these values excludes images.
SWEEPS = {
    "brightness_mean": ("<=", (30, 60, 90, 120)),
    "channel_clip_fraction": (">=", (.10, .25, .50, .75)),
    "saturation_mean": (">=", (.45, .55, .65, .75)),
    "high_saturation_fraction": (">=", (.25, .45, .65, .85)),
    "white_fraction": (">=", (.10, .25, .50, .75)),
    "dark_fraction": (">=", (.10, .25, .50, .75)),
    "sharpness_laplacian": ("<=", (2, 5, 20, 60)),
    "gray_std": ("<=", (2, 5, 10, 20)),
    "entropy_bits": ("<=", (2, 4, 5, 6)),
    "grid_excess": (">=", (1, 2, 4, 8)),
    "min_side": ("<=", (64, 128, 256, 512)),
}
REVIEW_CUTOFFS = {
    "high_saturation_fraction": .65, "white_fraction": .50, "dark_fraction": .50,
    "sharpness_laplacian": 5, "gray_std": 5, "grid_excess": 4, "min_side": 128,
}


def jsonl(path):
    with path.open(encoding="utf8") as stream:
        yield from map(json.loads, stream)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf8")


def rank(value):
    return hashlib.sha256(("42:" + value).encode()).digest()


def inventory(registry, families):
    family_map = {}
    if families.exists():
        for group in jsonl(families):
            for member in group["members"]:
                family_map[member] = group["family_id"]
    entries = {}
    missing_refs = Counter()

    def add(sha, ref, source, family, labels, method="unique"):
        item = entries.setdefault(sha, {"sha256": sha, "ref": None, "sources": set(),
                                        "families": set(), "labels": set(), "match_methods": set()})
        if ref and item["ref"] is None:
            item["ref"] = ref
        item["sources"].add(source)
        item["families"].add(family)
        item["labels"].update(labels)
        item["match_methods"].add(method)

    for row in jsonl(registry):
        ref = row["image_ref"]
        family = family_map.get(row["image_id"], row["image_id"])
        add(row["sha256"], ref, row["source"], family, ())
        for e in row["evidence"]:
            source = e["source"]
            location = SOURCES.get(source)
            available = location and Path(location[1]).exists()
            ref = ({"type": location[0], "path": location[1], "member": e["name"]}
                   if available else None)
            if not available:
                missing_refs[source] += 1
            labels = {a["target"] for a in e.get("original", [])}
            if e.get("folder_label"):
                labels.add("folder:" + e["folder_label"].lower())
            add(e["sha256"], ref, source, family, labels, e.get("match", {}).get("method", "unknown"))
    usable = []
    unavailable = Counter()
    for item in entries.values():
        if item["ref"] is None:
            unavailable.update(item["sources"])
            continue
        for key in ("sources", "families", "labels", "match_methods"):
            item[key] = sorted(item[key])
        usable.append(item)
    usable.sort(key=lambda r: r["sha256"])
    return usable, {"distinct_hashes_in_registry": len(entries),
                    "accessible_distinct_hashes": len(usable),
                    "unavailable_distinct_hashes": len(entries) - len(usable),
                    "unavailable_hashes_by_source_may_overlap": dict(unavailable),
                    "missing_original_references_by_source": dict(missing_refs),
                    "family_links_present": bool(family_map)}


def grid_excess(gray):
    """Difference between gradients on and immediately beside native 8px boundaries."""
    on, off = [], []
    for axis in (0, 1):
        g = gray if axis == 1 else gray.T
        positions = np.arange(8, g.shape[1], 8)
        positions = positions[positions + 1 < g.shape[1]]
        if not len(positions):
            continue
        center = g[:, positions].astype(np.int16)
        before = g[:, positions - 1].astype(np.int16)
        after = g[:, positions + 1].astype(np.int16)
        earlier = g[:, np.maximum(0, positions - 2)].astype(np.int16)
        on.append(float(np.abs(center - before).mean()))
        off.append(float((np.abs(after - center).mean() + np.abs(before - earlier).mean()) / 2))
    return float(np.mean(on) - np.mean(off)) if on else 0.0


def measure(raw):
    image = cv2.imdecode(np.frombuffer(raw, np.uint8),
                         cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError("Image could not be decoded")
    h, w = image.shape[:2]
    if min(h, w) < 1:
        raise ValueError("Image has an empty dimension")
    native_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    white = np.all(image >= 250, axis=2).mean()
    clip = np.any(image >= 250, axis=2).mean()
    dark = (native_gray <= 5).mean()
    scale = 512 / max(w, h)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    saturation = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = np.bincount(gray.ravel(), minlength=256).astype(float)
    p = hist[hist > 0] / gray.size
    return {
        "width": w, "height": h, "min_side": min(w, h),
        "brightness_mean": float(native_gray.mean()),
        "dark_fraction": float(dark), "white_fraction": float(white),
        "channel_clip_fraction": float(clip),
        "saturation_mean": float(saturation[:, :, 1].mean() / 255),
        "high_saturation_fraction": float(((saturation[:, :, 1] >= 217) &
                                         (saturation[:, :, 2] >= 51)).mean()),
        "sharpness_laplacian": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "gray_std": float(gray.std()),
        "entropy_bits": float(-(p * np.log2(p)).sum()),
        "grid_excess": grid_excess(native_gray),
    }


def matches(value, direction, threshold):
    return value >= threshold if direction == ">=" else value <= threshold


def flags(metrics):
    # Deliberately conservative example flags for visual inspection only.
    checks = {
        "high_saturation": metrics["high_saturation_fraction"] >= .65,
        "overexposed": metrics["white_fraction"] >= .50,
        "underexposed": metrics["dark_fraction"] >= .50,
        "low_sharpness": metrics["sharpness_laplacian"] <= 5,
        "near_uniform": metrics["gray_std"] <= 5,
        "grid_artifacts": metrics["grid_excess"] >= 4,
        "low_resolution": metrics["min_side"] <= 128,
    }
    return [name for name, value in checks.items() if value]


def open_stores(stack, entries):
    paths = sorted({e["ref"]["path"] for e in entries})
    return {path: stack.enter_context(ImageStore(Path(path))) for path in paths}


def read_bytes(item, stores):
    ref = item["ref"]
    with stores[ref["path"]].open(ref["member"]) as stream:
        raw = stream.read()
    if hashlib.sha256(raw).hexdigest() != item["sha256"]:
        raise ValueError("Image hash differs from registry")
    return raw


def run_measurements(entries, output, workers):
    cv2.setNumThreads(1)
    temporary = output / "metrics.jsonl.tmp"
    with ExitStack() as stack:
        stores = open_stores(stack, entries)

        def process(item):
            try:
                result = measure(read_bytes(item, stores))
                return {**item, "metrics": result, "flags": flags(result)}
            except (OSError, ValueError, KeyError, cv2.error) as exc:
                return {**item, "error": str(exc)}

        with temporary.open("w", encoding="utf8", newline="\n") as stream:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for start in range(0, len(entries), 256):
                    for result in pool.map(process, entries[start:start + 256]):
                        stream.write(json.dumps(result, separators=(",", ":")) + "\n")
                    stream.flush()
                    if start % 2048 == 0 or start + 256 >= len(entries):
                        print(f"Measured {min(start + 256, len(entries))}/{len(entries)}", flush=True)
    os.replace(temporary, output / "metrics.jsonl")


def font(size, bold=False):
    names = ("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


INK, MUTED, GRID = "#14243a", "#50627a", "#dce4ee"
COLORS = ["#167c94", "#df7841", "#7458ae", "#b84d69", "#4b8c56", "#8c673e", "#4f74bc"]


def label(draw, xy, value, size=16, fill=INK, bold=False, anchor=None):
    draw.text(xy, str(value), font=font(size, bold), fill=fill, anchor=anchor)


def format_tick(value, key):
    if "fraction" in key or key == "saturation_mean":
        return f"{value:.0%}"
    if abs(value) >= 100:
        return f"{value:.0f}"
    return f"{value:.1f}" if abs(value) < 10 else f"{value:.0f}"


def percent(value):
    return "<0.1%" if 0 < value < .001 else f"{value:.1%}"


def histograms(rows, output):
    canvas = Image.new("RGB", (1800, 1480), "#f4f7fb")
    draw = ImageDraw.Draw(canvas)
    label(draw, (30, 18), "Dental image quality distributions", 32, bold=True)
    label(draw, (30, 64), f"{len(rows):,} distinct accessible images | counts per bin | log scale for sharpness and size", 18, MUTED)
    for i, (key, (title, bounds, log)) in enumerate(METRICS.items()):
        x, y = 24 + (i % 3) * 592, 106 + (i // 3) * 338
        draw.rounded_rectangle((x, y, x + 576, y + 322), radius=12, fill="white", outline=GRID)
        values = np.array([r["metrics"][key] for r in rows], dtype=float)
        transform = np.log10(1 + np.maximum(values, 0)) if log else values
        if bounds is None:
            lo, hi = float(transform.min()), float(transform.max())
        else:
            lo, hi = bounds
        if hi <= lo:
            hi = lo + 1
        counts, edges = np.histogram(transform, bins=32, range=(lo, hi))
        label(draw, (x + 16, y + 12), title, 20, bold=True)
        label(draw, (x + 16, y + 40), f"Median {np.median(values):.2f} | 95th {np.percentile(values, 95):.2f}", 15, MUTED)
        l, t, r, b = x + 60, y + 73, x + 552, y + 275
        top = max(1, counts.max())
        for frac in (0, .5, 1):
            yy = b - frac * (b - t)
            draw.line((l, yy, r, yy), fill=GRID)
            label(draw, (l - 5, yy), f"{top * frac:,.0f}", 12, MUTED, anchor="rm")
        for j, n in enumerate(counts):
            left = l + j * (r - l) / 32
            right = l + (j + 1) * (r - l) / 32
            draw.rectangle((left + 1, b - n / top * (b - t), right - 1, b), fill=COLORS[i % len(COLORS)])
        for frac in (0, .5, 1):
            raw = lo + frac * (hi - lo)
            raw = 10 ** raw - 1 if log else raw
            label(draw, (l + frac * (r - l), b + 7), format_tick(raw, key), 12, MUTED,
                  anchor="ma" if frac == .5 else ("la" if frac == 0 else "ra"))
    canvas.save(output / "distributions.png")


def scatterplots(rows, output):
    canvas = Image.new("RGB", (1600, 730), "#f4f7fb")
    draw = ImageDraw.Draw(canvas)
    label(draw, (25, 18), "Quality signals compared", 30, bold=True)
    label(draw, (25, 60), "One dot per image. Darker regions contain more overlapping dots.", 17, MUTED)
    pairs = (("saturation_mean", "white_fraction"), ("entropy_bits", "sharpness_laplacian"))
    for i, (kx, ky) in enumerate(pairs):
        x0 = 20 + i * 790
        draw.rounded_rectangle((x0, 100, x0 + 770, 710), radius=12, fill="white", outline=GRID)
        xv = np.array([r["metrics"][kx] for r in rows])
        yv = np.array([r["metrics"][ky] for r in rows])
        log_y = METRICS[ky][2]
        if log_y:
            yv = np.log10(1 + np.maximum(yv, 0))
        xmin, xmax = METRICS[kx][1] or (float(xv.min()), float(xv.max()))
        ymin, ymax = (0, float(yv.max())) if log_y else (METRICS[ky][1] or (float(yv.min()), float(yv.max())))
        if xmax == xmin:
            xmax += 1
        if ymax == ymin:
            ymax += 1
        l, t, r, b = x0 + 95, 155, x0 + 735, 640
        label(draw, (x0 + 20, 114), f"{METRICS[ky][0]} vs {METRICS[kx][0]}", 19, bold=True)
        for frac in (0, .25, .5, .75, 1):
            xx, yy = l + frac * (r - l), b - frac * (b - t)
            draw.line((xx, t, xx, b), fill=GRID)
            draw.line((l, yy, r, yy), fill=GRID)
            label(draw, (xx, b + 8), format_tick(xmin + frac * (xmax - xmin), kx), 13, MUTED, anchor="ma")
            raw = ymin + frac * (ymax - ymin)
            label(draw, (l - 8, yy), format_tick(10 ** raw - 1 if log_y else raw, ky), 13, MUTED, anchor="rm")
        # Accumulate overlapping dots so dense areas remain visible.
        xs = np.clip(((xv - xmin) / (xmax - xmin) * (r - l)).astype(int), 0, r - l)
        ys = np.clip(((ymax - yv) / (ymax - ymin) * (b - t)).astype(int), 0, b - t)
        density = np.zeros((b - t + 5, r - l + 5), dtype=np.float32)
        for dx in range(3):
            for dy in range(3):
                np.add.at(density, (ys + dy, xs + dx), 1)
        alpha = np.minimum(.95, .22 + np.log1p(density) / 4)
        alpha[density == 0] = 0
        rgba = np.zeros((*density.shape, 4), dtype=np.uint8)
        rgba[:, :, :3] = (22, 124, 148)
        rgba[:, :, 3] = (alpha * 255).astype(np.uint8)
        canvas.paste(Image.fromarray(rgba), (l - 1, t - 1), Image.fromarray(rgba))
        draw = ImageDraw.Draw(canvas)
        label(draw, (x0 + 420, 685), METRICS[kx][0], 16, MUTED, anchor="ma")
    canvas.save(output / "scatter.png")


def summarize(rows, output, coverage):
    by_source = defaultdict(Counter)
    all_flags = Counter()
    for row in rows:
        all_flags.update(row["flags"])
        for source in row["sources"]:
            by_source[source]["images"] += 1
            by_source[source].update(row["flags"])
    sweep = {}
    for key, (direction, thresholds) in SWEEPS.items():
        sweep[key] = [{"operator": direction, "threshold": t,
                       "count": sum(matches(r["metrics"][key], direction, t) for r in rows)}
                      for t in thresholds]
    percentiles = {key: dict(zip(("min", "p01", "p05", "p25", "median", "p75", "p95", "p99", "max"),
                                  map(float, np.percentile([r["metrics"][key] for r in rows],
                                                          [0, 1, 5, 25, 50, 75, 95, 99, 100])), strict=True))
                   for key in METRICS}
    families = defaultdict(set)
    for row in rows:
        for family in row["families"]:
            families[family].add(row["sha256"])
    summary = {"coverage": coverage, "measured": len(rows), "flag_counts": dict(all_flags),
               "images_with_any_candidate_flag": sum(bool(r["flags"]) for r in rows),
               "candidate_flag_cutoffs": REVIEW_CUTOFFS,
               "candidate_photo_families": len(families),
               "candidate_families_with_multiple_distinct_hashes": sum(len(v) > 1 for v in families.values()),
               "images_in_multi_hash_candidate_families": len(set().union(*(v for v in families.values() if len(v) > 1))),
               "source_counts_may_overlap": {s: dict(c) for s, c in sorted(by_source.items())},
               "percentiles": percentiles, "threshold_sweeps": sweep,
               "limitations": ["Flags are unvalidated candidates, never automatic exclusions.",
                               "Source counts can overlap for byte-identical images.",
                               "Existing family links are candidates; image statistics cannot identify anatomy.",
                               "Grid excess is a heuristic and can respond to genuine edges.",
                               "Sharpness and saturation use images resized to a 512px longest side."]}
    write_json(output / "summary.json", summary)
    # Each bar is a percentage within its source. Categories can overlap.
    sources = sorted(by_source, key=lambda s: -by_source[s]["images"])
    flag_names = ("high_saturation", "overexposed", "underexposed", "low_sharpness",
                  "near_uniform", "grid_artifacts", "low_resolution")
    width, height = 1500, 140 + len(sources) * 36
    canvas = Image.new("RGB", (width, height), "#f4f7fb")
    draw = ImageDraw.Draw(canvas)
    label(draw, (25, 14), "Candidate flags by source", 30, bold=True)
    label(draw, (25, 55), "Percent of each source. Flags overlap and have no verified rejection meaning.", 17, MUTED)
    for j, name in enumerate(flag_names):
        label(draw, (270 + j * 170, 93), name.replace("_", " "), 13, COLORS[j], bold=True)
    for i, source in enumerate(sources):
        y = 125 + i * 36
        counts = by_source[source]
        label(draw, (20, y), f"{source} ({counts['images']:,})", 15)
        for j, name in enumerate(flag_names):
            pct = counts[name] / counts["images"]
            x = 270 + j * 170
            draw.rounded_rectangle((x, y + 3, x + 105, y + 19), radius=3, fill=GRID)
            if pct:
                draw.rounded_rectangle((x, y + 3, x + max(2, 105 * pct), y + 19), radius=3, fill=COLORS[j])
            label(draw, (x + 109, y), percent(pct), 12, MUTED)
    canvas.save(output / "flags_by_source.png")


def sweep_chart(rows, output):
    height = 115 + math.ceil(len(SWEEPS) / 2) * 255
    canvas = Image.new("RGB", (1400, height), "#f4f7fb")
    draw = ImageDraw.Draw(canvas)
    label(draw, (25, 15), "How many images would each cutoff flag?", 30, bold=True)
    label(draw, (25, 57), "Exploratory thresholds. Bars show percent of all measured images, from 0 to 100%.", 17, MUTED)
    for i, (key, (direction, thresholds)) in enumerate(SWEEPS.items()):
        x, y = 20 + (i % 2) * 690, 105 + (i // 2) * 255
        draw.rounded_rectangle((x, y, x + 675, y + 240), radius=12, fill="white", outline=GRID)
        label(draw, (x + 14, y + 8), METRICS[key][0], 19, bold=True)
        for j, threshold in enumerate(thresholds):
            count = sum(matches(r["metrics"][key], direction, threshold) for r in rows)
            pct = count / len(rows)
            yy = y + 44 + j * 46
            label(draw, (x + 14, yy), f"{direction} {threshold:g}", 15, MUTED)
            draw.rounded_rectangle((x + 110, yy + 2, x + 510, yy + 20), radius=4, fill=GRID)
            if pct:
                draw.rounded_rectangle((x + 110, yy + 2, x + 110 + max(2, 400 * pct), yy + 20),
                                       radius=4, fill=COLORS[i % len(COLORS)])
            label(draw, (x + 520, yy), f"{percent(pct)} ({count:,})", 15)
    canvas.save(output / "threshold_sweeps.png")


def sheet_selections(rows, per_group):
    ordered = sorted(rows, key=lambda r: rank(r["sha256"]))
    selections = {"random": ordered[:max(24, per_group)]}
    for key, (direction, _) in SWEEPS.items():
        reverse = direction == ">="
        selections[key] = sorted(ordered, key=lambda r: r["metrics"][key], reverse=reverse)[:per_group]
        if key in REVIEW_CUTOFFS:
            cutoff = REVIEW_CUTOFFS[key]
            near = sorted(ordered, key=lambda r: abs(r["metrics"][key] - cutoff))
            selections[key + "__near"] = near[:per_group]
    by_source = defaultdict(list)
    for row in ordered:
        by_source[row["sources"][0]].append(row)
    selections["source_balanced"] = [r for source in sorted(by_source) for r in by_source[source][:3]]
    # Sample distinct candidate families in the ranges most useful for choosing cutoffs.
    bands = {
        "high_saturation_fraction": ((.25, .45), (.45, .65), (.65, 1.01)),
        "white_fraction": ((.10, .25), (.25, .50)),
    }
    for key, ranges in bands.items():
        for low, high in ranges:
            selected, seen = [], set()
            for row in ordered:
                if not low <= row["metrics"][key] < high or seen.intersection(row["families"]):
                    continue
                selected.append(row)
                seen.update(row["families"])
                if len(selected) >= per_group:
                    break
            selections[f"{key}__band_{low:g}_{high:g}"] = selected
    return selections


def contact_sheets(rows, output, per_group):
    directory = output / "sheets"
    directory.mkdir(exist_ok=True)
    selections = sheet_selections(rows, per_group)
    lookup = {r["sha256"]: r for group in selections.values() for r in group}
    links = []
    with ExitStack() as stack:
        stores = open_stores(stack, lookup.values())
        for key, group in selections.items():
            pages = []
            metric = key.split("__")[0] if key.split("__")[0] in SWEEPS else None
            for start in range(0, len(group), 12):
                page = Image.new("RGB", (1280, 1000), "#14243a")
                draw = ImageDraw.Draw(page)
                label(draw, (15, 8), f"{key.replace('_', ' ')} | {start + 1}-{min(start + 12, len(group))}", 22, "white", True)
                for j, row in enumerate(group[start:start + 12]):
                    x, y = (j % 4) * 320, 43 + (j // 4) * 318
                    import io
                    with Image.open(io.BytesIO(read_bytes(row, stores))) as original:
                        thumb = ImageOps.contain(ImageOps.exif_transpose(original).convert("RGB"), (306, 230))
                    page.paste(thumb, (x + (320 - thumb.width) // 2, y + (232 - thumb.height) // 2))
                    detail = (f"{row['metrics'][metric]:.3f}" if metric else ", ".join(row["flags"]) or "no flags")
                    label(draw, (x + 8, y + 236), f"{row['sources'][0]} | {row['sha256'][:10]}", 15, "white")
                    label(draw, (x + 8, y + 257), detail[:40], 14, "#ffd18a")
                    label(draw, (x + 8, y + 278), ", ".join(row["flags"])[:40] or "no flags", 12, "#a7c5db")
                filename = f"{key}_{start // 12 + 1:02}.jpg"
                page.save(directory / filename, quality=91)
                pages.append(filename)
            links.extend((key, name) for name in pages)
    write_json(output / "sheet_samples.json",
               {key: [r["sha256"] for r in group] for key, group in selections.items()})
    figures = "".join(f'<figure><a href="sheets/{html.escape(name)}"><img loading="lazy" '
                      f'src="sheets/{html.escape(name)}"></a><figcaption>{html.escape(key)} - '
                      f'{html.escape(name)}</figcaption></figure>' for key, name in links)
    (output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Dental pixel quality audit</title>'
        '<style>body{font:16px system-ui;background:#f4f7fb;color:#14243a;margin:24px}'
        'main{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:16px}'
        'img{width:100%;height:auto}figure{margin:0;background:white;padding:8px}</style>'
        '<h1>Dental pixel quality audit</h1><p>Click a sheet for full size. Ranked examples are exploratory.</p>'
        '<p><a href="distributions.png">Distributions</a> | <a href="scatter.png">Scatterplots</a> | '
        '<a href="flags_by_source.png">Source flags</a> | <a href="threshold_sweeps.png">Cutoff sweeps</a> | '
        '<a href="summary.json">Statistics and sweeps</a></p>'
        f'<main>{figures}</main>', encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--families", type=Path, default=FAMILIES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--per-group", type=int, default=24)
    parser.add_argument("--limit", type=int, help="Deterministic sample for smoke checks only")
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.per_group < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers, per-group and limit must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.render_only:
        coverage = json.loads((args.output / "coverage.json").read_text(encoding="utf8"))
    else:
        if (args.output / "metrics.jsonl").exists():
            parser.error("Output already contains metrics. Use a new directory or --render-only.")
        entries, coverage = inventory(args.registry, args.families)
        if args.limit:
            entries = sorted(entries, key=lambda r: rank(r["sha256"]))[:args.limit]
            coverage["sample_limit"] = args.limit
        write_json(args.output / "coverage.json", coverage)
        run_measurements(entries, args.output, args.workers)
    results = list(jsonl(args.output / "metrics.jsonl"))
    good = [r for r in results if "metrics" in r]
    if not good:
        raise ValueError("No images measured")
    coverage["read_errors"] = len(results) - len(good)
    summarize(good, args.output, coverage)
    histograms(good, args.output)
    scatterplots(good, args.output)
    sweep_chart(good, args.output)
    contact_sheets(good, args.output, args.per_group)
    print(f"Finished {len(good):,} measured images. Open {args.output / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
