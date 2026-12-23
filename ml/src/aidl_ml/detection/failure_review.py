"""Build local, diverse contact sheets from held-source predictions."""

import argparse
import csv
import json
from collections import defaultdict
from html import escape
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from aidl_ml.detection import CLASSES
from aidl_ml.detection.dataset_export import OFFICIAL_ROOT
from aidl_ml.detection.diagnostics import font
from aidl_ml.detection.failure_detector import (
    load_rows,
    match_scored_boxes,
    rank,
    scored_record,
)
from aidl_ml.detection.failure_map import supported
from aidl_ml.detection.geometry import loose_pairs
from aidl_ml.detection.shortcut_study import open_image


def unique_families(items, limit):
    seen, chosen = set(), []
    for item in items:
        if item["group"] not in seen:
            chosen.append(item)
            seen.add(item["group"])
            if len(chosen) == limit:
                break
    return chosen


def diverse(items, limit):
    buckets = defaultdict(list)
    for item in items:
        buckets[item["source"]].append(item)
    queues = [unique_families(buckets[s], limit) for s in sorted(buckets)]
    order = [q[i] for i in range(max(map(len, queues), default=0)) for q in queues if i < len(q)]
    return unique_families(order, limit)


def draw_card(item):
    with Image.open(item["path"]) as im:
        im = im.convert("RGB")
        draw = ImageDraw.Draw(im)
        w, h = im.size
        for a in item.get("context_references", []):
            draw.rectangle([v*(w if j % 2 == 0 else h) for j, v in enumerate(a["box"])],
                           outline="#73a685", width=max(1, round(w/350)))
        for boxes, color in ((item.get("references", []), "#20e56d"), (item.get("predictions", []), "#ff9a26")):
            for a in boxes:
                draw.rectangle([v*(w if j % 2 == 0 else h) for j, v in enumerate(a["box"])],
                               outline=color, width=max(2, round(w/180)))
        thumb = ImageOps.contain(im, (376, 244))
    card = Image.new("RGB", (390, 306), "#182332")
    card.paste(thumb, ((390-thumb.width)//2, (244-thumb.height)//2))
    d = ImageDraw.Draw(card)
    d.text((8, 247), f'{item["outcome"]} | {item["source"]} | {item["score"]:.3f}',
           fill="white", font=font(17))
    d.text((8, 275), item["id"][4:20], fill="#b9c9dd", font=font(15))
    return card


def write_bank(candidates, output, outcomes, detector=False):
    output.mkdir(parents=True, exist_ok=False)
    counts = {}
    with (output / "bank.jsonl").open("w", encoding="utf8") as f:
        for (c, source, outcome), items in sorted(candidates.items()):
            for item in unique_families(items, 5):
                f.write(json.dumps(item) + "\n")
    for c in CLASSES:
        selections = {}
        for outcome in outcomes:
            pool = [item for (cls, _, o), items in candidates.items() if cls == c and o == outcome for item in items]
            selections[outcome] = diverse(pool, 24)
            counts[f"{c}/{outcome}"] = len(selections[outcome])
        folder = output / c
        folder.mkdir()
        for start in range(0, max(map(len, selections.values()), default=0), 4):
            sheet = Image.new("RGB", (1560, 55 + 306*len(outcomes)), "#101827")
            d = ImageDraw.Draw(sheet)
            legend = "green: reference | orange: selected prediction" if detector else "image classifier | green: reference"
            d.text((12, 12), f"{c} | {legend}", fill="white", font=font(20))
            for ri, outcome in enumerate(outcomes):
                for col, item in enumerate(selections[outcome][start:start+4]):
                    sheet.paste(draw_card(item), (col*390, 55+ri*306))
            sheet.save(folder / f"sheet_{start//4+1:02d}.jpg", quality=90)
    (output / "counts.json").write_text(json.dumps(counts, indent=2), encoding="utf8")


def image_bank(cache, matrix, output):
    meta = json.loads((cache / "rows.json").read_text(encoding="utf8"))
    rows = meta["rows"]
    canonical = {r["id"]: r for r in load_rows(OFFICIAL_ROOT)}
    report = json.loads((matrix / "matrix.json").read_text(encoding="utf8"))
    baseline = report["recipes"].index("baseline")*len(report["seeds"])
    candidates = defaultdict(list)
    for source, data in sorted(report["sources"].items()):
        with np.load(matrix / f"{source}.npz") as f:
            indices, scores = f["indices"], f["scores"][baseline]
        classes = sorted({m["class"] for m in data["metrics"]})
        for c in classes:
            ci = CLASSES.index(c)
            for j, i in enumerate(indices):
                r = rows[int(i)]
                if c in r["ambiguous"] or (c in r["positive"] and not supported(r, source, c)):
                    continue
                score = float(scores[j, ci])
                positive = c in r["positive"]
                outcome = ("TP" if score >= .5 else "FN") if positive else ("FP" if score >= .5 else None)
                if outcome is None:
                    continue
                original = canonical[r["id"]]
                refs = [a for a in original["references"].get(source, []) if a["target"] == c]
                item = {"id": r["id"], "group": r["group"], "source": source, "class": c, "outcome": outcome,
                        "score": score, "path": r["path"], "references": refs,
                        "other_positive": [v for v in r["positive"] if v != c],
                        "label_status": "source_positive" if positive else "unlabelled_or_negative"}
                candidates[c, source, outcome].append(item)
    for (_, _, outcome), items in candidates.items():
        items.sort(key=lambda a: (a["score"] if outcome == "FN" else -a["score"], rank(a["id"])))
    write_bank(candidates, output, ("TP", "FP", "FN"))


def detector_bank(detector, output):
    report = json.loads((detector / "report.json").read_text(encoding="utf8"))
    candidates = defaultdict(list)
    for source, result in sorted(report["sources"].items()):
        with (detector / source / "predictions.jsonl").open(encoding="utf8") as f:
            for r in map(scored_record, map(json.loads, f)):
                refs = r["references"]
                preds = [p for p in r["predictions"] if p["score"] >= .25 and p["target"] in result["scores"]]
                matches, up, ua = match_scored_boxes(refs, preds)
                loose = loose_pairs(refs, preds, up, ua)
                lp, la = {v["prediction"] for v in loose}, {v["annotation"] for v in loose}

                def add(outcome, c, score, ai=None, pi=None, overlap=None, *,
                        row=r, origin=source, references=refs, predictions=preds):
                    item = {"id": row["id"], "group": row["group"], "source": origin, "class": c,
                            "outcome": outcome, "score": score, "path": row["path"], "iou": overlap,
                            "references": [references[ai]] if ai is not None else [],
                            "context_references": [a for i, a in enumerate(references) if i != ai and a["target"] == c],
                            "predictions": [predictions[pi]] if pi is not None else [],
                            "label_status": "source_reference" if ai is not None else "unlabelled_or_negative"}
                    candidates[c, origin, outcome].append(item)

                for ai, pi, ov in matches:
                    add("TP", refs[ai]["target"], preds[pi]["score"], ai, pi, ov)
                for v in loose:
                    ai, pi = v["annotation"], v["prediction"]
                    add("LOC", refs[ai]["target"], preds[pi]["score"], ai, pi, v["iou"])
                for pi in up:
                    if pi not in lp:
                        add("FP", preds[pi]["target"], preds[pi]["score"], pi=pi)
                for ai in ua:
                    if ai not in la:
                        best = max((p["score"] for p in preds if p["target"] == refs[ai]["target"]), default=0.)
                        add("FN", refs[ai]["target"], best, ai=ai)
    for (_, _, outcome), items in candidates.items():
        items.sort(key=lambda a: (a["score"] if outcome == "FN" else -a["score"], rank(a["id"])))
    write_bank(candidates, output, ("TP", "FP", "FN", "LOC"), detector=True)


def normal_bank(cache, output, limit=36, source_filter=None):
    """Review deterministic, family-distinct samples of the proposed all-zero labels."""
    meta = json.loads((cache / "rows.json").read_text(encoding="utf8"))
    rows = meta["rows"][meta["canonical_count"]:]
    output.mkdir(parents=True, exist_ok=False)
    for source, label in (("mio", "healthy"), ("school_normal", "folder_normal"), ("mio", "gingivitis")):
        if source_filter and source != source_filter:
            continue
        pool = sorted((r for r in rows if r["source"] == source and r.get("label") == label),
                      key=lambda r: rank(r["id"]))
        chosen = unique_families(pool, limit)
        for start in range(0, len(chosen), 12):
            sheet = Image.new("RGB", (1560, 55+3*280), "#101827")
            d = ImageDraw.Draw(sheet)
            d.text((12, 12), f"{source} | {label} | family-distinct sample", fill="white", font=font(20))
            for j, r in enumerate(chosen[start:start+12]):
                im = ImageOps.contain(open_image(r), (380, 244))
                x, y = (j % 4)*390, 55+(j//4)*280
                sheet.paste(im, (x+(390-im.width)//2, y+(244-im.height)//2))
                d.text((x+8, y+248), r["id"][-24:], fill="#b9c9dd", font=font(14))
            sheet.save(output / f"{source}_{label}_{start//12+1}.jpg", quality=90)


def scored_normals(cache, matrix, output, source):
    """Show the strongest disease scores on held-family healthy examples."""
    meta = json.loads((cache / "rows.json").read_text(encoding="utf8"))
    report = json.loads((matrix / "matrix.json").read_text(encoding="utf8"))
    baseline = report["recipes"].index("baseline") * len(report["seeds"])
    with np.load(matrix / f"{source}.npz") as f:
        ids = f["external_indices"].tolist()
        scores = f["external_scores"][baseline:baseline+len(report["seeds"]), :, :7].mean(0)
    selected = [j for j, i in enumerate(ids) if meta["rows"][i].get("label") == "healthy"]
    output.mkdir(parents=True, exist_ok=False)
    for ci, c in enumerate(CLASSES):
        top = sorted(selected, key=lambda j: -scores[j, ci])[:12]
        sheet = Image.new("RGB", (1560, 55+3*306), "#101827")
        ImageDraw.Draw(sheet).text((12, 12), f"MIO healthy | {c} score | no disease boxes", fill="white", font=font(20))
        for col, j in enumerate(top):
            row = meta["rows"][ids[j]]
            image = ImageOps.contain(open_image(row), (376, 244))
            card = Image.new("RGB", (390, 306), "#182332")
            card.paste(image, ((390-image.width)//2, (244-image.height)//2))
            ImageDraw.Draw(card).text((8, 250), f'{scores[j, ci]:.3f} | {row["id"][-22:]}',
                                      fill="white", font=font(15))
            sheet.paste(card, ((col % 4)*390, 55+(col//4)*306))
        sheet.save(output / f"{c}.jpg", quality=90)


def confusions(cache, matrix, output):
    """Count apparent false positives by the other recorded conditions."""
    if output.exists():
        raise FileExistsError(output)
    meta = json.loads((cache / "rows.json").read_text(encoding="utf8"))
    report = json.loads((matrix / "matrix.json").read_text(encoding="utf8"))
    result = {"note": "Other labels can overlap. Unlabelled pairs may contain the target.",
              "threshold": .5, "sources": {}}
    recipes = [r for r in ("baseline", "combined_healthy") if r in report["recipes"]]
    for source, entry in report["sources"].items():
        classes = {v["class"] for v in entry["metrics"]}
        with np.load(matrix / f"{source}.npz") as f:
            ids, scores = f["indices"].tolist(), f["scores"]
        cells = {}
        for c in sorted(classes):
            ci = CLASSES.index(c)
            for other in CLASSES:
                if c == other:
                    continue
                use = [j for j, i in enumerate(ids) if other in meta["rows"][i]["positive"]
                       and c not in meta["rows"][i]["positive"] and c not in meta["rows"][i]["ambiguous"]]
                if not use:
                    continue
                values = {}
                for recipe in recipes:
                    ri = report["recipes"].index(recipe)
                    values[recipe] = [int((scores[ri*len(report["seeds"])+si, use, ci] >= .5).sum())
                                      for si in range(len(report["seeds"]))]
                cells[f"{c}/{other}"] = {"images": len(use), "false_positive_counts_by_seed": values}
        result["sources"][source] = cells
    output.write_text(json.dumps(result, indent=2), encoding="utf8")


def matched_pairs(rows, features, positives, negatives, limit=150):
    """Pair distinct families by frozen image similarity without using model scores."""
    def families(indices, cap):
        chosen, seen = [], set()
        for i in sorted(indices, key=lambda j: rank(rows[j]["id"])):
            if rows[i]["group"] not in seen:
                chosen.append(i)
                seen.add(rows[i]["group"])
                if len(chosen) == cap:
                    break
        return chosen

    pos, neg = families(positives, limit), families(negatives, limit * 4)
    if min(len(pos), len(neg)) < 5:
        return []
    a, b = features[pos], features[neg]
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-9)
    similarities = a @ b.T
    available, pairs = set(range(len(neg))), []
    for i, p in enumerate(pos):
        candidates = [j for j in available if rows[p]["group"] != rows[neg[j]]["group"]]
        if candidates:
            j = max(candidates, key=lambda k: (similarities[i, k], -k))
            available.remove(j)
            pairs.append((p, neg[j], float(similarities[i, j])))
    return pairs


def matched(cache, matrix, output):
    if output.exists():
        raise FileExistsError(output)
    meta = json.loads((cache / "rows.json").read_text(encoding="utf8"))
    report = json.loads((matrix / "matrix.json").read_text(encoding="utf8"))
    from aidl_ml.detection.data import sha
    if report["rows_sha256"] != sha(cache / "rows.json") or report["features_sha256"] != sha(cache / "features.npz"):
        raise ValueError("Matrix and feature cache differ")
    features = np.load(cache / "features.npz")["x"]
    rows, result = meta["rows"], {"note": "Same-source, different-family pairs. Negatives are unlabelled proxies. "
                                 "Pairs use frozen feature cosine similarity, capped at 150 positives and 600 negatives.",
                                 "sources": {}}
    for source in report["sources"]:
        with np.load(matrix / f"{source}.npz") as f:
            indices, scores = f["indices"].tolist(), f["scores"]
        positions = {i: j for j, i in enumerate(indices)}
        cells = {}
        for c in report["eligible"]:
            if source not in report["eligible"][c]:
                continue
            ci = CLASSES.index(c)
            pos = [i for i in indices if supported(rows[i], source, c)]
            for kind in ("unlabelled", "other_condition"):
                neg = [i for i in indices if c not in rows[i]["positive"] and c not in rows[i]["ambiguous"]
                       and (kind == "unlabelled" or rows[i]["positive"])]
                pairs = matched_pairs(rows, features, pos, neg)
                if not pairs:
                    continue
                recipes = {}
                for ri, recipe in enumerate(report["recipes"]):
                    values = []
                    for si, seed in enumerate(report["seeds"]):
                        p = scores[ri*len(report["seeds"])+si, :, ci]
                        gaps = [float(p[positions[a]] - p[positions[b]]) for a, b, _ in pairs]
                        values.append({"seed": seed, "ranking_accuracy": float(np.mean([(g > 0)+.5*(g == 0) for g in gaps])),
                                       "mean_score_gap": float(np.mean(gaps))})
                    recipes[recipe] = values
                cells[f"{c}/{kind}"] = {"pairs": len(pairs), "mean_cosine": float(np.mean([v for _, _, v in pairs])),
                                         "recipes": recipes}
        result["sources"][source] = cells
    output.write_text(json.dumps(result, indent=2), encoding="utf8")


def recognition_chart(summaries, output):
    """Draw the same equal-source AP summaries as the CSV, with seed SD."""
    recipes = (("baseline", "Baseline", "#64748b"), ("combined", "Combined", "#2563eb"),
               ("combined_healthy", "Combined + healthy", "#0f766e"))
    lookup = {(r["class"], r["recipe"]): r for r in summaries}
    left, width, top, step = 180, 420, 100, 66
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="590" viewBox="0 0 760 590">',
             '<rect width="760" height="590" fill="white"/>',
             '<g font-family="Arial,sans-serif" font-size="12" fill="#1e293b">',
             '<text x="20" y="28" font-size="20" font-weight="bold">Held-source image recognition</text>',
             '<text x="20" y="48">Mean source AP, error bars show standard deviation across 3 seeds</text>']
    for i, (_, label, color) in enumerate(recipes):
        x = 20 + i * 190
        parts += [f'<rect x="{x}" y="64" width="12" height="12" fill="{color}"/>',
                  f'<text x="{x+18}" y="75">{label}</text>']
    for tick in range(6):
        x = left + width*tick/5
        parts += [f'<path d="M{x} 90 V562" stroke="#e2e8f0"/>',
                  f'<text x="{x}" y="580" text-anchor="middle">{tick/5:.1f}</text>']
    for ci, c in enumerate(CLASSES):
        y = top + ci*step
        parts.append(f'<text x="{left-10}" y="{y+24}" text-anchor="end">{escape(c.replace("_", " "))}</text>')
        for ri, (recipe, _, color) in enumerate(recipes):
            row = lookup.get((c, recipe), {})
            value, sd = row.get("mean_source_ap"), row.get("seed_std")
            if value is None:
                if ri == 0:
                    parts.append(f'<text x="{left+8}" y="{y+24}" fill="#64748b">No independent AP</text>')
                continue
            yy, end = y + ri*16, left + width*value
            parts.append(f'<rect x="{left}" y="{yy}" width="{width*value:.1f}" height="12" fill="{color}"/>')
            if sd is not None:
                lo, hi = left+width*max(0, value-sd), left+width*min(1, value+sd)
                parts.append(f'<path d="M{lo:.1f} {yy+6} H{hi:.1f} M{lo:.1f} {yy+3} V{yy+9} '
                             f'M{hi:.1f} {yy+3} V{yy+9}" stroke="#0f172a" fill="none"/>')
            parts.append(f'<text x="{end+width*(sd or 0)+6:.1f}" y="{yy+10}">{value:.3f}</text>')
    parts.append('</g></svg>')
    output.write_text("\n".join(parts), encoding="utf8")


def report_tables(root, output):
    """Export compact, reviewable tables from the local study artifacts."""
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)

    def read(path):
        return json.loads((root / path).read_text(encoding="utf8"))

    def table(name, fields, records):
        with (output / name).open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)

    matrix = read("matrix/matrix.json")
    records = []
    for source, data in matrix["sources"].items():
        for m in data["metrics"]:
            row = {"source": source, "class": m["class"], "recipe": m["recipe"],
                   "holdout_status": "eligible" if source in matrix["eligible"][m["class"]] else "limited",
                   "positive": m["positive"], "unknown_or_negative": m["unknown_or_negative"],
                   "positive_families": m["positive_families"],
                   "unknown_or_negative_families": m["unknown_or_negative_families"]}
            for seed in m["seeds"]:
                row[f'ap_seed{seed["seed"]}'] = seed.get("ap")
            for key, name in (("ap", "ap"), ("f1_at_0.5", "f1"), ("recall_at_0.5", "recall"), ("fpr_at_0.5", "fpr")):
                value = m["summary"][key] or {}
                row[name+"_mean"], row[name+"_std"] = value.get("mean"), value.get("std")
            records.append(row)
    fields = ["source", "class", "recipe", "holdout_status", "positive", "unknown_or_negative", "positive_families",
              "unknown_or_negative_families", *[f"ap_seed{s}" for s in matrix["seeds"]],
              *[f"{m}_{v}" for m in ("ap", "f1", "recall", "fpr") for v in ("mean", "std")]]
    table("recognition.csv", fields, records)

    confusion_rows = []
    for source, data in matrix["sources"].items():
        for cell in data["metrics"]:
            for seed in cell["seeds"]:
                if "tp_at_0.5" not in seed:
                    continue
                tp, fp = seed["tp_at_0.5"], seed["fp_at_0.5"]
                confusion_rows.append({"source": source, "class": cell["class"], "recipe": cell["recipe"],
                                       "seed": seed["seed"], "tp": tp, "fp_proxy": fp,
                                       "fn": cell["positive"]-tp,
                                       "tn_proxy": cell["unknown_or_negative"]-fp})
    table("confusion_at_0.5.csv", ["source", "class", "recipe", "seed", "tp", "fp_proxy", "fn", "tn_proxy"],
          confusion_rows)

    summaries = []
    for c in CLASSES:
        for recipe in matrix["recipes"]:
            cells = [m for s, data in matrix["sources"].items() if s in matrix["eligible"][c]
                     for m in data["metrics"] if m["class"] == c and m["recipe"] == recipe
                     and m["summary"]["ap"] is not None]
            per_seed = [float(np.mean([m["seeds"][i]["ap"] for m in cells]))
                        for i in range(len(matrix["seeds"]))] if cells else []
            summaries.append({"class": c, "recipe": recipe, "scored_sources": len(cells),
                              "mean_source_ap": float(np.mean(per_seed)) if per_seed else None,
                              "seed_std": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else None})
    table("recognition_summary.csv", ["class", "recipe", "scored_sources", "mean_source_ap", "seed_std"], summaries)
    recognition_chart(summaries, output / "recognition.svg")

    healthy_rows = []
    for source, data in matrix["sources"].items():
        for cell in data["healthy_family_holdout"]:
            mio = cell["mio"] or {}
            cofire = cell.get("healthy_and_disease_at_0.5", {})
            healthy_rows.append({"source_fold": source, "recipe": cell["recipe"], "seed": cell["seed"],
                                 "mio_positive": mio.get("positive"), "mio_unknown_or_negative": mio.get("unlabelled_or_negative"),
                                 "mio_ap": mio.get("ap"), "mio_f1": mio.get("f1_at_0.5"),
                                 "school_normal_n": cell["school_normal_n"],
                                 "school_normal_recall": cell["school_normal_recall_at_0.5"],
                                 **{name+"_cofire": cofire.get(name) for name in ("mio_healthy", "mio_gingivitis", "school_normal")}})
    table("healthy.csv", ["source_fold", "recipe", "seed", "mio_positive", "mio_unknown_or_negative", "mio_ap",
                          "mio_f1", "school_normal_n", "school_normal_recall", "mio_healthy_cofire",
                          "mio_gingivitis_cofire", "school_normal_cofire"], healthy_rows)

    domain = read("domain/domain.json")
    records = []
    for source, data in domain["sources"].items():
        seen = {v["class"]: v for v in data["source_seen"]}
        for held in data["source_held"]:
            row = {"source": source, "class": held["class"],
                   "holdout_status": "eligible" if source in matrix["eligible"][held["class"]] else "limited",
                   "positive": held["positive"],
                   "unknown_or_negative": held["unknown_or_negative"], "validation_images": data["validation_images"]}
            for name, m in (("held", held), ("seen", seen[held["class"]])):
                for key in ("ap", "recall_at_0.5"):
                    stat = m["summary"][key] or {}
                    row[f"{name}_{key}_mean"], row[f"{name}_{key}_std"] = stat.get("mean"), stat.get("std")
            records.append(row)
    table("domain.csv", ["source", "class", "holdout_status", "positive", "unknown_or_negative", "validation_images",
          *[f"{n}_{k}_{v}" for n in ("held", "seen") for k in ("ap", "recall_at_0.5") for v in ("mean", "std")]], records)

    geometry = read("geometry_complete/geometry.json")
    records = []
    for key, value in geometry["cells"].items():
        c, source = key.split("/")
        row = {"class": c, "source": source, "images": value["images"], "boxes": value["boxes"]}
        for measure in ("width", "height", "area", "pixel_aspect", "center_x", "center_y", "boxes_per_image",
                        "same_class_overlap_pairs"):
            for q in ("p10", "p50", "p90"):
                row[f"{measure}_{q}"] = value[measure].get(q)
        records.append(row)
    table("geometry.csv", ["class", "source", "images", "boxes",
          *[f"{m}_{q}" for m in ("width", "height", "area", "pixel_aspect", "center_x", "center_y",
                                "boxes_per_image", "same_class_overlap_pairs") for q in ("p10", "p50", "p90")]], records)
    records = []
    for key, v in geometry["shared_photo_source_pairs"].items():
        c, a, b = key.split("/")
        records.append({"class": c, "source_a": a, "source_b": b, "images": v["images"],
                        "matched_boxes": v["matched_boxes"], "median_iou": v["iou"].get("p50"),
                        "median_area_ratio": v["area_ratio"].get("p50"),
                        "a_broad": v["broad_cover_counts"].get("left", 0),
                        "b_broad": v["broad_cover_counts"].get("right", 0)})
    table("shared_boxes.csv", ["class", "source_a", "source_b", "images", "matched_boxes", "median_iou",
                              "median_area_ratio", "a_broad", "b_broad"], records)

    if (root / "matched.json").exists():
        records = []
        for source, cells in read("matched.json")["sources"].items():
            for key, cell in cells.items():
                c, kind = key.split("/")
                for recipe, seeds in cell["recipes"].items():
                    for seed in seeds:
                        records.append({"source": source, "class": c, "negative_type": kind,
                                        "pairs": cell["pairs"], "mean_cosine": cell["mean_cosine"],
                                        "recipe": recipe, **seed})
        table("matched.csv", ["source", "class", "negative_type", "pairs", "mean_cosine", "recipe", "seed",
                              "ranking_accuracy", "mean_score_gap"], records)

    if (root / "confusions.json").exists():
        records = []
        for source, cells in read("confusions.json")["sources"].items():
            for key, cell in cells.items():
                c, other = key.split("/")
                for recipe, counts in cell["false_positive_counts_by_seed"].items():
                    for seed, count in zip(matrix["seeds"], counts):
                        records.append({"source": source, "predicted_class": c, "recorded_class": other,
                                        "images": cell["images"], "recipe": recipe, "seed": seed,
                                        "false_positive_proxy": count})
        table("cross_class.csv", ["source", "predicted_class", "recorded_class", "images", "recipe", "seed",
                                  "false_positive_proxy"], records)

    cnn_rows, healthy_cnn_rows = [], []
    for name in ("finetune/finetune.json", "finetune_healthy/finetune.json"):
        if not (root / name).exists():
            continue
        for source, data in read(name)["sources"].items():
            for run in data["runs"]:
                if run.get("healthy_holdout"):
                    h = run["healthy_holdout"]
                    healthy_cnn_rows.append({"source_fold": source, "seed": run["seed"],
                                             "mio_positive": h["mio"]["positive"],
                                             "mio_unknown_or_negative": h["mio"]["unlabelled_or_negative"],
                                             "mio_ap": h["mio"]["ap"], "mio_f1": h["mio"]["f1_at_0.5"],
                                             "school_normal_n": h["school_normal_n"],
                                             "school_normal_recall": h["school_recall_at_0.5"]})
                for cell in run["metrics"]:
                    values = cell["seeds"][0]
                    cnn_rows.append({"source": source, "class": cell["class"], "recipe": run["recipe"],
                                     "holdout_status": "eligible" if source in matrix["eligible"][cell["class"]] else "limited",
                                     "seed": run["seed"], "best_epoch": run["best_epoch"],
                                     "positive": cell["positive"], "unknown_or_negative": cell["unknown_or_negative"],
                                     "ap": values.get("ap"), "f1_at_0.5": values.get("f1_at_0.5"),
                                     "recall_at_0.5": values.get("recall_at_0.5"),
                                     "fpr_at_0.5": values.get("fpr_at_0.5")})
    table("finetune.csv", ["source", "class", "recipe", "holdout_status", "seed", "best_epoch", "positive", "unknown_or_negative",
                           "ap", "f1_at_0.5", "recall_at_0.5", "fpr_at_0.5"], cnn_rows)
    table("finetune_healthy.csv", ["source_fold", "seed", "mio_positive", "mio_unknown_or_negative", "mio_ap",
                                   "mio_f1", "school_normal_n", "school_normal_recall"], healthy_cnn_rows)

    box_rows = []
    for name, recipe in (("detector/report.json", "baseline"), ("teacher_student/report.json", "teacher")):
        if not (root / name).exists():
            continue
        for source, data in read(name)["sources"].items():
            for c, values in data["scores"].items():
                box_rows.append({"source": source, "class": c, "recipe": recipe, **values})
    table("detector.csv", ["source", "class", "recipe", "reference_boxes", "predictions", "ap50",
                           "recall50_at_0.25"], box_rows)

    fusion_rows = []
    if (root / "fusion.json").exists():
        for source, cells in read("fusion.json")["sources"].items():
            for c, cell in cells.items():
                fusion_rows.append({"source": source, "class": c, "recipe": "raw", "seed": 42,
                                    "reference_boxes": cell["reference_boxes"], "ap50": cell["raw_ap50"]})
                for recipe in ("baseline", "combined_healthy"):
                    for seed in cell.get(recipe, []):
                        fusion_rows.append({"source": source, "class": c, "recipe": recipe,
                                            "reference_boxes": cell["reference_boxes"], **seed})
    table("fusion.csv", ["source", "class", "recipe", "seed", "reference_boxes", "ap50"], fusion_rows)

    extras = {"manifest_sha256": matrix["manifest_sha256"], "seeds": matrix["seeds"],
              "recipes": matrix["recipes"], "detector": read("detector/report.json"),
              "teacher_preview": read("teacher_preview/summary.json")}
    for name in ("fusion.json", "teacher_student/report.json",
                 "finetune/finetune.json", "finetune_healthy/finetune.json"):
        if (root / name).exists():
            extras[name] = read(name)
    (output / "experiments.json").write_text(json.dumps(extras, separators=(",", ":")), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("image")
    a.add_argument("--cache", type=Path, required=True)
    a.add_argument("--matrix", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    d = sub.add_parser("detector")
    d.add_argument("--detector", type=Path, required=True)
    d.add_argument("--output", type=Path, required=True)
    n = sub.add_parser("normal")
    n.add_argument("--cache", type=Path, required=True)
    n.add_argument("--output", type=Path, required=True)
    n.add_argument("--limit", type=int, default=36)
    n.add_argument("--source", choices=("mio", "school_normal"))
    s = sub.add_parser("scored-normal")
    s.add_argument("--cache", type=Path, required=True)
    s.add_argument("--matrix", type=Path, required=True)
    s.add_argument("--output", type=Path, required=True)
    s.add_argument("--source", default="ods")
    c = sub.add_parser("confusions")
    c.add_argument("--cache", type=Path, required=True)
    c.add_argument("--matrix", type=Path, required=True)
    c.add_argument("--output", type=Path, required=True)
    m = sub.add_parser("matched")
    m.add_argument("--cache", type=Path, required=True)
    m.add_argument("--matrix", type=Path, required=True)
    m.add_argument("--output", type=Path, required=True)
    t = sub.add_parser("tables")
    t.add_argument("--root", type=Path, required=True)
    t.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.command == "image":
        image_bank(args.cache, args.matrix, args.output)
    elif args.command == "detector":
        detector_bank(args.detector, args.output)
    elif args.command == "normal":
        normal_bank(args.cache, args.output, args.limit, args.source)
    elif args.command == "scored-normal":
        scored_normals(args.cache, args.matrix, args.output, args.source)
    elif args.command == "confusions":
        confusions(args.cache, args.matrix, args.output)
    elif args.command == "matched":
        matched(args.cache, args.matrix, args.output)
    else:
        report_tables(args.root, args.output)
