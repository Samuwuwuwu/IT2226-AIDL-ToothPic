"""Review and apply a non-destructive color-damage filter to the candidate view."""

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from aidl_ml.datasets.manifest import ImageStore
from audit_dental_pixel_quality import font, jsonl, write_json
from filter_dental_augmentations import AUDIT, OUTPUT, RESULTS, ROOT
from match_dental_photo_families import file_hash
from merge_dental_candidates import write_lines
from audit_roboflow_candidates import CLASSES
from fit_dental_color_forest import OUTPUT as FOREST, load_scores

# These are screening heuristics. They do not establish that an image was augmented.
PILOT_RULES = {"absolute_high_saturation": .40, "absolute_chroma_clipped": .08,
         "relative_high_saturation": .30, "relative_saturation_gap": .15,
         "relative_clip_gap": .04, "reference_max_high_saturation": .35}
RULES = {**PILOT_RULES, "absolute_high_saturation": .30, "absolute_chroma_clipped": .01}
GUARD = {"min_warm_clipped": .01, "min_warm_share": .50}
EXTREME_WARM_CLIP = .04
FOREST_CUTOFF = .99
PREVIOUS_AUDIT = Path("data/audits/dental_augmentation_screen_v2")
PREVIOUS_FLAGS = Path("data/audits/dental_augmentation_flags_review_v1")


def same_images(sample, audit):
    expected = sample["audit_run_sha256"]
    if expected == file_hash(audit / "run.json"):
        return True
    if not (PREVIOUS_AUDIT / "run.json").exists() or expected != file_hash(PREVIOUS_AUDIT / "run.json"):
        return False
    old = json.loads((PREVIOUS_AUDIT / "run.json").read_text(encoding="utf8"))
    new = json.loads((audit / "run.json").read_text(encoding="utf8"))
    return old["parent_run_sha256"] == new["parent_run_sha256"]


def warm_guard(metrics):
    # Blue gloves and other colored objects can also clip RGB channels.
    return (metrics["warm_clipped"] >= GUARD["min_warm_clipped"]
            and metrics["warm_clipped"] / max(metrics["chroma_clipped"], 1e-9) >= GUARD["min_warm_share"])


def load_audit(root, audit):
    run = json.loads((audit / "run.json").read_text(encoding="utf8"))
    if run["parent_run_sha256"] != file_hash(root / "run.json"):
        raise ValueError("Audit belongs to a different parent split")
    for name, digest in run["outputs"].items():
        if file_hash(audit / name) != digest:
            raise ValueError(f"Audit checksum mismatch: {name}")
    metrics = {r["image_id"]: r["metrics"] for r in jsonl(audit / "metrics.jsonl")}
    pairs = list(jsonl(audit / "aligned_pairs.jsonl"))
    return metrics, pairs


def decisions(metrics, pairs, rules=RULES):
    reasons = defaultdict(list)
    for ident, m in metrics.items():
        if (m["high_saturation"] >= rules["absolute_high_saturation"]
                and m["chroma_clipped"] >= rules["absolute_chroma_clipped"]):
            reasons[ident].append({"reason": "extreme_color_clipping"})
    for pair in pairs:
        # Pair a/b contain identifiers. Measurements use color_a/color_b.
        for ident, ref, a, b in ((pair["a"], pair["b"], pair["color_a"], pair["color_b"]),
                                 (pair["b"], pair["a"], pair["color_b"], pair["color_a"])):
            if (a["high_saturation"] >= rules["relative_high_saturation"]
                    and b["high_saturation"] <= rules["reference_max_high_saturation"]
                    and a["high_saturation"] - b["high_saturation"] >= rules["relative_saturation_gap"]
                    and a["chroma_clipped"] - b["chroma_clipped"] >= rules["relative_clip_gap"]):
                reasons[ident].append({"reason": "color_outlier_against_aligned_copy", "reference": ref,
                                       "correlation": pair["correlation"]})
    return dict(reasons)


def guarded_decisions(metrics, pairs):
    return {i: reasons for i, reasons in decisions(metrics, pairs).items() if warm_guard(metrics[i])}


def final_decisions(metrics, pairs, scores):
    if set(metrics) != set(scores):
        raise ValueError("Forest and color audit image IDs differ")
    flags = guarded_decisions(metrics, pairs)
    for ident, metrics_for_image in metrics.items():
        if warm_guard(metrics_for_image) and metrics_for_image["warm_clipped"] >= EXTREME_WARM_CLIP:
            flags.setdefault(ident, []).append({"reason": "extreme_warm_channel_clipping"})
    for ident, score in scores.items():
        if score["global_rank"] >= FOREST_CUTOFF:
            flags.setdefault(ident, []).append({"reason": "global_color_forest_extreme",
                                               "rank": score["global_rank"]})
    return flags


def category(ident, metrics, flags):
    reasons = {r["reason"] for r in flags.get(ident, [])}
    if "color_outlier_against_aligned_copy" in reasons:
        return "paired_flag"
    if reasons:
        return "absolute_flag"
    sat = metrics[ident]["high_saturation"]
    return ("unflagged_extreme" if sat >= .65 else "unflagged_high" if sat >= .45 else
            "unflagged_elevated" if sat >= .30 else "unflagged_middle" if sat >= .10 else "unflagged_control")


def sample(root, audit, output, per_band=30, seed=42):
    metrics, pairs = load_audit(root, audit)
    flags = decisions(metrics, pairs, PILOT_RULES)
    pools = defaultdict(list)
    for ident in sorted(metrics):
        pools[category(ident, metrics, flags)].append(ident)
    rank = lambda band, ident: hashlib.sha256(f"{seed}:{band}:{ident}".encode()).digest()
    selected = [ident for band, pool in sorted(pools.items())
                for ident in sorted(pool, key=lambda i: rank(band, i))[:per_band]]
    selected.sort(key=lambda i: rank("display", i))
    metadata = {"seed": seed, "per_band": per_band, "ids": selected,
                "populations": {k: len(v) for k, v in pools.items()}, "rules": PILOT_RULES,
                "audit_run_sha256": file_hash(audit / "run.json")}
    render_sample(root, output, metadata)
    return {"sampled": len(selected), "populations": metadata["populations"]}


def sample_flags(root, audit, pilot, output):
    metrics, pairs = load_audit(root, audit)
    previous = json.loads((pilot / "sample.json").read_text(encoding="utf8"))
    if not same_images(previous, audit):
        raise ValueError("Pilot belongs to another audit")
    flags = guarded_decisions(metrics, pairs)
    seen = set(previous["ids"])
    if (PREVIOUS_FLAGS / "sample.json").exists():
        old_flags = json.loads((PREVIOUS_FLAGS / "sample.json").read_text(encoding="utf8"))
        if not same_images(old_flags, audit):
            raise ValueError("Previous flag sample belongs to another audit")
        seen.update(old_flags["ids"])
    ids = sorted(set(flags) - seen)
    metadata = {"ids": ids, "rules": RULES, "guard": GUARD, "audit_run_sha256": file_hash(audit / "run.json")}
    render_sample(root, output, metadata)
    return {"sampled": len(ids), "total_flags": len(flags)}


def render_sample(root, output, metadata):
    rows = {r["image_id"]: r for s in ("train", "valid", "test") for r in jsonl(root / f"{s}.jsonl")}
    selected = metadata["ids"]
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    write_json(output / "sample.json", metadata)
    with ExitStack() as stack:
        stores = {}
        for start in range(0, len(selected), 16):
            page = Image.new("RGB", (1280, 1040), "#17283b")
            draw = ImageDraw.Draw(page)
            draw.text((16, 8), "Blinded color-damage sample", font=font(21, True), fill="white")
            for j, ident in enumerate(selected[start:start + 16]):
                ref = rows[ident]["image_ref"]
                if ref["path"] not in stores:
                    stores[ref["path"]] = stack.enter_context(ImageStore(Path(ref["path"])))
                with stores[ref["path"]].open(ref["member"]) as stream, Image.open(stream) as image:
                    thumb = ImageOps.contain(image.convert("RGB"), (308, 220))
                x, y = (j % 4) * 320, 38 + (j // 4) * 250
                page.paste(thumb, (x + (320 - thumb.width) // 2, y + (220 - thumb.height) // 2))
                draw.text((x + 8, y + 222), f"{start + j + 1:03}", font=font(17, True), fill="white")
            page.save(output / f"sheet_{start // 16 + 1:02}.jpg", quality=93)


def summarize(root, audit, output, results, labels=None, flag_labels=None, forest=FOREST):
    metrics, pairs = load_audit(root, audit)
    scores = load_scores(forest, audit)
    flags = final_decisions(metrics, pairs, scores)
    rows = [r for s in ("train", "valid", "test") for r in jsonl(root / f"{s}.jsonl")]
    if set(metrics) != {r["image_id"] for r in rows}:
        raise ValueError("Audit image IDs differ from parent")
    def counts(items):
        groups = {r["split_group_id"] for r in items}
        labels = {(r["split_group_id"], a["target"]) for r in items for a in r["annotations"]}
        return {"records": len(items), "groups": len(groups), "classes": dict(Counter(c for _, c in labels)),
                "splits": dict(Counter(r["split"] for r in items))}
    kept = [r for r in rows if r["image_id"] not in flags]
    removed = [r for r in rows if r["image_id"] in flags]
    before, after = counts(rows), counts(kept)
    report = {"rules": RULES, "guard": GUARD, "extreme_warm_clip": EXTREME_WARM_CLIP,
              "global_forest_rank_cutoff": FOREST_CUTOFF,
              "before": before, "kept": after, "excluded": counts(removed),
              "groups_fully_removed": before["groups"] - after["groups"],
              "class_groups_lost": {c: n - after["classes"].get(c, 0) for c, n in before["classes"].items()},
              "excluded_by_source": dict(Counter(r["primary_source"] for r in removed)),
              "unguarded_flags": len(decisions(metrics, pairs)),
              "reasons": dict(Counter(reason for rr in flags.values() for reason in {v["reason"] for v in rr})),
              "note": "Class counts use photo-group/class pairs. Excluded records remain in the parent. "
                      "Flags indicate extreme color damage, with unverified augmentation origin. No pixels are changed."}
    if labels:
        sample_data = json.loads((labels.parent / "sample.json").read_text(encoding="utf8")) if labels.name == "observer_labels.json" else None
        saved = json.loads(labels.read_text(encoding="utf8"))
        if sample_data:
            if not same_images(sample_data, audit) or sample_data["rules"] != PILOT_RULES:
                raise ValueError("Visual sample configuration changed")
            judgments = {ident: saved[str(i)] for i, ident in enumerate(sample_data["ids"], 1)}
        else:
            judgments = saved["labels_by_image_id"]
        if flag_labels:
            extra = json.loads((flag_labels.parent / "sample.json").read_text(encoding="utf8"))
            if (extra["audit_run_sha256"] != file_hash(audit / "run.json")
                    or extra["rules"] != RULES or extra.get("guard") != GUARD):
                raise ValueError("Flag review configuration changed")
            more = json.loads(flag_labels.read_text(encoding="utf8"))
            judgments.update({ident: more[str(i)] for i, ident in enumerate(extra["ids"], 1)})
        visual = defaultdict(Counter)
        for ident, label in judgments.items():
            if label not in {"fried", "clear", "unclear"}:
                raise ValueError("Invalid visual judgment")
            visual[category(ident, metrics, flags)][label] += 1
        report["visual_sample"] = {k: dict(v) for k, v in visual.items()}
        report["visual_flag_review"] = dict(Counter(judgments[i] for i in flags if i in judgments))
        report["unreviewed_flags"] = len(set(flags) - judgments.keys())
        write_json(results / "visual_review.json", {"labels_by_image_id": judgments,
                   "note": "Single-observer visual judgments of color damage. Unclear cases remain uncertain."})
    results.mkdir(parents=True, exist_ok=True)
    write_json(results / "summary.json", report)
    draw_chart(results / "class_balance.png", report)
    if output is None:
        return report
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=output.name + ".building-", dir=output.parent) as tmp:
        stage = Path(tmp) / "view"
        stage.mkdir()
        for split in ("train", "valid", "test"):
            write_lines(stage / f"{split}.jsonl", (r for r in kept if r["split"] == split))
        write_lines(stage / "quality.jsonl", (r for r in jsonl(root / "quality.jsonl") if r["image_id"] not in flags))
        write_lines(stage / "excluded.jsonl", ({"image_id": r["image_id"], "group": r["split_group_id"],
                    "source": r["primary_source"], "labels": sorted({a["target"] for a in r["annotations"]}),
                    "metrics": metrics[r["image_id"]], "forest": scores[r["image_id"]],
                    "reasons": flags[r["image_id"]]} for r in removed))
        write_json(stage / "summary.json", report)
        write_json(stage / "run.json", {"policy": "experimental_color_screened_v1", "rules": RULES, "guard": GUARD,
                   "extreme_warm_clip": EXTREME_WARM_CLIP,
                   "global_forest_rank_cutoff": FOREST_CUTOFF, "forest_run_sha256": file_hash(forest / "run.json"),
                   "parent_run_sha256": file_hash(root / "run.json"), "audit_run_sha256": file_hash(audit / "run.json"),
                   "script_sha256": file_hash(Path(__file__)),
                   "outputs": {p.name: file_hash(p) for p in sorted(stage.iterdir())}})
        os.replace(stage, output)
    return report


def draw_chart(path, report):
    image = Image.new("RGB", (1400, 690), "#f4f7fb")
    d = ImageDraw.Draw(image)
    subject = "padding filtering" if "excluded_by_kind" in report else "color-damage filtering"
    d.text((24, 12), f"Photo groups before and after {subject}", font=font(28, True), fill="#14243a")
    d.text((24, 52), "Gray: before    Teal: retained | groups can carry multiple classes", font=font(17), fill="#50627a")
    maximum = max(report["before"]["classes"].values(), default=1)
    for i, label in enumerate(CLASSES):
        y = 100 + i * 82
        d.text((22, y + 10), label.replace("_", " "), font=font(18, True), fill="#14243a")
        for j, (key, color) in enumerate((("before", "#64748b"), ("kept", "#168499"))):
            n = report[key]["classes"].get(label, 0)
            width = 950 * n / maximum
            yy = y + j * 25
            d.rectangle((250, yy, 250 + width, yy + 18), fill=color)
            d.text((258 + width, yy), f"{n:,}", font=font(16), fill="#14243a")
    image.save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("sample", "sample-flags", "build"))
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--audit", type=Path, default=AUDIT)
    p.add_argument("--sample", type=Path, default=Path("data/audits/dental_augmentation_sample_v1"))
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--forest", type=Path, default=FOREST)
    p.add_argument("--labels", type=Path)
    p.add_argument("--flag-sample", type=Path, default=Path("data/audits/dental_color_flags_review_v1"))
    p.add_argument("--flag-labels", type=Path)
    args = p.parse_args()
    if args.action == "sample":
        result = sample(args.root, args.audit, args.sample)
    elif args.action == "sample-flags":
        result = sample_flags(args.root, args.audit, args.sample, args.flag_sample)
    else:
        args.results.mkdir(parents=True, exist_ok=True)
        result = summarize(args.root, args.audit, args.output, args.results, args.labels, args.flag_labels, args.forest)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
