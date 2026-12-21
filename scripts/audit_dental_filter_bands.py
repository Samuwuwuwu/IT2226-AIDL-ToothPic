"""Sample and evaluate mechanical quality filters on the merged family view.

Run `sample` first, inspect its local sheets, then provide the visual labels to
`report`. Profile results are simulations and never change the split.
"""

import argparse
import hashlib
import html
import json
import math
import random
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from aidl_ml.datasets.manifest import ImageStore
from audit_dental_pixel_quality import font, jsonl, write_json
from audit_roboflow_candidates import CLASSES

ROOT = Path("data/splits/dental_family_candidate_v2")
GROUPED_ROOT = Path("data/splits/dental_family_candidate_grouped_v2")
AUDIT = Path("data/audits/dental_filter_bands_v4")
RESULTS = Path("ml/results/dental_candidate_merge_v1")

# Half-open intervals. The final upper bound is infinity.
EDGES = {
    "high_saturation_fraction": [0, .10, .25, .45, .65, float("inf")],
    "white_fraction": [0, .10, .25, .50, .75, float("inf")],
    "dark_fraction": [0, .10, .25, .50, .75, float("inf")],
    "sharpness_laplacian": [0, 2, 5, 20, 60, float("inf")],
    "grid_excess": [float("-inf"), 1, 2, 4, 8, float("inf")],
    "min_side": [0, 64, 128, 256, 512, float("inf")],
}
PROFILES = ("none", "conservative", "balanced", "broad")
RULES = {
    "conservative": "saturation >= .80, white/dark >= .90, sharpness <= 2 and gray std <= 10, or side < 48",
    "balanced": "saturation >= .65, white/dark >= .75, sharpness <= 5 and gray std <= 18, or side < 96",
    "broad": "saturation >= .45, white/dark >= .50, sharpness <= 20, side < 256, or grid excess >= 4",
}


def profile(m):
    sat, white, dark = (m[k] for k in ("high_saturation_fraction", "white_fraction", "dark_fraction"))
    sharp, std, side, grid = (m[k] for k in ("sharpness_laplacian", "gray_std", "min_side", "grid_excess"))
    if sat >= .80 or white >= .90 or dark >= .90 or (sharp <= 2 and std <= 10) or side < 48:
        return "conservative"
    if sat >= .65 or white >= .75 or dark >= .75 or (sharp <= 5 and std <= 18) or side < 96:
        return "balanced"
    if sat >= .45 or white >= .50 or dark >= .50 or sharp <= 20 or side < 256 or grid >= 4:
        return "broad"
    return "none"


def rejected(tier, policy):
    return tier != "none" and PROFILES.index(tier) <= PROFILES.index(policy)


def rank(seed, key, image):
    return hashlib.sha256(f"{seed}:{key}:{image}".encode()).digest()


def band_name(lo, hi):
    def fmt(x):
        return "inf" if x == float("inf") else "-inf" if x == float("-inf") else f"{x:g}"
    return f"[{fmt(lo)}, {fmt(hi)})"


def make_sample(rows, seed, per_band, per_tier):
    by_id = {r["image_id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Expected one representative per family")
    strata, chosen = {}, set()
    for key, edges in EDGES.items():
        for lo, hi in zip(edges, edges[1:]):
            name = f"{key} {band_name(lo, hi)}"
            pool = [r["image_id"] for r in rows if lo <= r["metrics"][key] < hi]
            sample = sorted(pool, key=lambda i: rank(seed, name, i))[:per_band]
            strata[name] = {"population": len(pool), "sample": sample}
            chosen.update(sample)
    for tier in PROFILES:
        pool = [r["image_id"] for r in rows if profile(r["metrics"]) == tier]
        sample = sorted(pool, key=lambda i: rank(seed, "tier:" + tier, i))[:per_tier]
        strata["tier:" + tier] = {"population": len(pool), "sample": sample}
        chosen.update(sample)
    order = sorted(chosen, key=lambda i: rank(seed, "display", i))
    return by_id, strata, order


def sample(args):
    if args.output.exists():
        raise FileExistsError(f"{args.output} exists. Choose a new output directory.")
    rows = list(jsonl(args.root / "quality.jsonl"))
    by_id, strata, order = make_sample(rows, args.seed, args.per_band, args.per_tier)
    args.output.mkdir(parents=True)
    (args.output / "sheets").mkdir()
    review = {"seed": args.seed, "per_band": args.per_band, "per_tier": args.per_tier,
              "strata": strata, "display_order": order,
              "quality_sha256": hashlib.sha256((args.root / "quality.jsonl").read_bytes()).hexdigest()}
    write_json(args.output / "sample.json", review)
    with ExitStack() as stack:
        stores = {}
        for start in range(0, len(order), 16):
            page = Image.new("RGB", (1280, 1040), "#17283b")
            draw = ImageDraw.Draw(page)
            draw.text((16, 8), f"Visual quality sample | {start + 1}-{min(start + 16, len(order))}",
                      font=font(21, True), fill="white")
            for n, image_id in enumerate(order[start:start + 16], start + 1):
                r, ref = by_id[image_id], by_id[image_id]["image_ref"]
                if ref["path"] not in stores:
                    stores[ref["path"]] = stack.enter_context(ImageStore(Path(ref["path"])))
                with stores[ref["path"]].open(ref["member"]) as stream:
                    with Image.open(stream) as im:
                        thumb = ImageOps.contain(ImageOps.exif_transpose(im).convert("RGB"), (308, 220))
                cell = (n - start - 1)
                x, y = (cell % 4) * 320, 38 + (cell // 4) * 250
                page.paste(thumb, (x + (320 - thumb.width) // 2, y + (220 - thumb.height) // 2))
                draw.text((x + 8, y + 222), f"{n:03}", font=font(17, True), fill="white")
            page.save(args.output / "sheets" / f"sheet_{start // 16 + 1:02}.jpg", quality=93)
    links = "".join(f'<a href="sheets/{p.name}"><img src="sheets/{p.name}"></a>'
                    for p in sorted((args.output / "sheets").glob("*.jpg")))
    (args.output / "index.html").write_text("<!doctype html><meta charset='utf-8'><title>Quality sample</title>"
        "<style>body{font:16px system-ui}img{width:360px;margin:5px}</style>" + links, encoding="utf8")
    print(f"Created {len(order)} blinded samples in {args.output}")


def wilson(k, n):
    if not n:
        return [0., 1.]
    z = 1.96
    p, d = k / n, 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    delta = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0., center - delta), min(1., center + delta)]


def weighted_estimate(tier_samples, policy, trials=1500):
    """Stratified bootstrap of decidable visual judgments, weighted by tier size."""
    def calculate(samples):
        counts = Counter()
        for tier, population, labels in samples:
            for label in labels:
                counts[rejected(tier, policy), label] += population / len(labels)
        tp, fp = counts[True, "severe"], counts[True, "clear"]
        fn, tn = counts[False, "severe"], counts[False, "clear"]
        ratio = lambda a, b: a / b if b else None
        return {"severe_flagged": round(tp), "clear_flagged": round(fp), "severe_kept": round(fn),
                "clear_kept": round(tn), "unclear_flagged": round(counts[True, "unclear"]),
                "unclear_kept": round(counts[False, "unclear"]),
                "precision_among_decidable": ratio(tp, tp + fp),
                "recall_among_decidable": ratio(tp, tp + fn),
                "specificity_among_decidable": ratio(tn, tn + fp)}

    nonempty = [(tier, n, labels) for tier, n, labels in tier_samples if n and labels]
    result = calculate(nonempty)
    rng, draws = random.Random(42), defaultdict(list)
    for _ in range(trials):
        sample = [(tier, n, rng.choices(labels, k=len(labels))) for tier, n, labels in nonempty]
        for key, value in calculate(sample).items():
            if key.endswith("decidable") and value is not None:
                draws[key].append(value)
    result["bootstrap_95"] = {key: [values[round(.025 * (len(values) - 1))],
                                   values[round(.975 * (len(values) - 1))]]
                              for key, samples in draws.items() if (values := sorted(samples))}
    return result


def draw_balance(path, scenarios):
    w, h = 1500, 720
    im = Image.new("RGB", (w, h), "#f4f7fb")
    d = ImageDraw.Draw(im)
    d.text((24, 12), "Class balance by mechanical filter", font=font(30, True), fill="#14243a")
    d.text((24, 53), "Photo groups with each class | labels can overlap | counts after simulated filtering",
           font=font(17), fill="#50627a")
    colors = ("#64748b", "#168499", "#d97736", "#8655a6")
    maximum = max(1, max(s["classes"].get(c, 0) for s in scenarios.values() for c in CLASSES))
    for i, c in enumerate(CLASSES):
        y = 96 + i * 83
        d.text((22, y + 15), c.replace("_", " "), font=font(18, True), fill="#14243a")
        for j, name in enumerate(PROFILES):
            n = scenarios[name]["classes"].get(c, 0)
            yy = y + j * 17
            d.rectangle((240, yy, 240 + 1000 * n / maximum, yy + 13), fill=colors[j])
            d.text((250 + 1000 * n / maximum, yy - 2), f"{n:,}", font=font(13), fill="#14243a")
    for j, name in enumerate(PROFILES):
        x = 24 + j * 230
        d.rectangle((x, 694, x + 17, 709), fill=colors[j])
        d.text((x + 24, 691), name, font=font(15), fill="#14243a")
    im.save(path)


def draw_bands(path, bands):
    im = Image.new("RGB", (1350, 145 + len(EDGES) * 112), "#f4f7fb")
    d = ImageDraw.Draw(im)
    d.text((22, 12), "Visible usability by metric band", font=font(28, True), fill="#14243a")
    d.text((22, 52), "One observer, stratified sample. Orange is severe, grey is unclear, blue is clear.",
           font=font(16), fill="#50627a")
    for i, key in enumerate(EDGES):
        y = 96 + i * 112
        d.text((18, y + 24), key.replace("_", " "), font=font(17, True), fill="#14243a")
        entries = [(f"{key} {band_name(lo, hi)}", bands[f"{key} {band_name(lo, hi)}"])
                   for lo, hi in zip(EDGES[key], EDGES[key][1:])]
        for j, (name, b) in enumerate(entries):
            x, n = 280 + j * 211, b["reviewed"]
            d.text((x, y), name.split(" ", 1)[1], font=font(14), fill="#14243a")
            left = x
            for state, color in (("clear", "#168499"), ("unclear", "#94a3b8"), ("severe", "#d97736")):
                width = 180 * b["labels"].get(state, 0) / max(1, n)
                if width:
                    d.rectangle((left, y + 25, left + width, y + 44), fill=color)
                left += width
            d.text((x, y + 51), f"{b['labels'].get('severe', 0)}/{n} severe", font=font(14), fill="#50627a")
    im.save(path)


def report(args):
    rows = list(jsonl(args.root / "quality.jsonl"))
    review = json.loads((args.output / "sample.json").read_text(encoding="utf8"))
    if hashlib.sha256((args.root / "quality.jsonl").read_bytes()).hexdigest() != review["quality_sha256"]:
        raise ValueError("Quality manifest changed since sampling")
    labels = json.loads(args.labels.read_text(encoding="utf8"))
    if "labels_by_image_id" in labels:
        by_image = labels["labels_by_image_id"]
        if set(by_image) != set(review["display_order"]):
            raise ValueError("Saved visual judgments do not match the sampled images")
        labels = {str(i): by_image[ident] for i, ident in enumerate(review["display_order"], 1)}
    states = {}
    for i, image_id in enumerate(review["display_order"], 1):
        state = labels.get(str(i))
        if state not in {"clear", "unclear", "severe"}:
            raise ValueError(f"Missing or invalid visual label for sample {i}")
        states[image_id] = state
    bands = {}
    for name, s in review["strata"].items():
        counts = Counter(states[i] for i in s["sample"])
        bands[name] = {"population": s["population"], "reviewed": len(s["sample"]), "labels": dict(counts),
                       "severe_wilson_95": wilson(counts["severe"], len(s["sample"]))}
    scenarios = {}
    for policy in PROFILES:
        keep = [r for r in rows if not rejected(profile(r["metrics"]), policy)]
        group = lambda r: r.get("split_group_id", r["family_id"])
        all_groups, kept_groups = {group(r) for r in rows}, {group(r) for r in keep}
        labels = {(group(r), c) for r in keep for c in r["labels"]}
        sources = {(group(r), r["primary_source"]) for r in keep}
        scenarios[policy] = {"families_kept": len(kept_groups), "families_flagged": len(all_groups - kept_groups),
                             "records_kept": len(keep), "records_flagged": len(rows) - len(keep),
                             "classes": dict(Counter(c for _, c in labels)),
                             "sources": dict(Counter(s for _, s in sources))}
        # The four tier samples are disjoint and sampled uniformly within tier.
        tiers = [(tier, review["strata"]["tier:" + tier]["population"],
                  [states[i] for i in review["strata"]["tier:" + tier]["sample"]]) for tier in PROFILES]
        scenarios[policy]["weighted_visual_estimate"] = weighted_estimate(tiers, policy)
    args.results.mkdir(parents=True, exist_ok=True)
    write_json(args.results / "filter_audit.json", {"scenarios": scenarios, "bands": bands, "rules": RULES,
        "reviewed_unique_images": len(states), "sample_sha256": hashlib.sha256(
            (args.output / "sample.json").read_bytes()).hexdigest(),
        "limitations": "Single-observer visual quality judgments, not clinical labels. Unclear cases are "
                       "excluded from precision/recall estimates. Tier-weighted estimates are exploratory; "
                       "small strata and source differences can make them unstable. Bootstrap intervals can "
                       "miss unseen errors. Visual estimates are per image record, and linked records can be "
                       "correlated. Group counts retain a group when any record passes. No filters were applied."})
    write_json(args.results / "visual_review.json", {"sample_sha256": hashlib.sha256(
        (args.output / "sample.json").read_bytes()).hexdigest(), "labels_by_image_id": states})
    draw_balance(args.results / "class_balance_by_filter.png", scenarios)
    draw_bands(args.results / "quality_bands.png", bands)
    print(json.dumps({k: {"kept": v["families_kept"], "flagged": v["families_flagged"],
                          "estimate": v["weighted_visual_estimate"]} for k, v in scenarios.items()}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("sample", "report"))
    parser.add_argument("--root", type=Path, default=GROUPED_ROOT)
    parser.add_argument("--output", type=Path, default=AUDIT)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-band", type=int, default=10)
    parser.add_argument("--per-tier", type=int, default=24)
    args = parser.parse_args()
    if args.per_band < 1 or args.per_tier < 1 or (args.action == "report" and not args.labels):
        parser.error("Positive sample sizes and --labels for report are required")
    (sample if args.action == "sample" else report)(args)


if __name__ == "__main__":
    main()
