"""Compare color rules and isolation scores against blinded thumbnail judgments."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from audit_dental_augmentation_filter import (
    EXTREME_WARM_CLIP, final_decisions, guarded_decisions, load_audit, same_images, warm_guard,
)
from audit_dental_pixel_quality import font, jsonl, write_json
from filter_dental_augmentations import AUDIT, ROOT
from fit_dental_color_forest import OUTPUT as FOREST, RESULTS, load_scores
from match_dental_photo_families import file_hash


def load_judgments(audit, forest, samples):
    judgments = {}
    for path in samples:
        metadata = json.loads((path / "sample.json").read_text(encoding="utf8"))
        if "audit_run_sha256" in metadata:
            if not same_images(metadata, audit):
                raise ValueError(f"Sample belongs to another image set: {path}")
        elif metadata.get("forest_run_sha256") != file_hash(forest / "run.json"):
            raise ValueError(f"Sample belongs to another forest: {path}")
        labels = json.loads((path / "observer_labels.json").read_text(encoding="utf8"))
        for i, ident in enumerate(metadata["ids"], 1):
            label = labels[str(i)]
            if label not in {"fried", "clear", "unclear"}:
                raise ValueError("Unknown visual judgment")
            if ident in judgments and judgments[ident] != label:
                raise ValueError("Conflicting visual judgments")
            judgments[ident] = label
    return judgments


def histogram(path, metrics, scores):
    fields = (("High saturation fraction", [m["high_saturation"] for m in metrics.values()]),
              ("RGB chroma clipping", [m["chroma_clipped"] for m in metrics.values()]),
              ("Global isolation score", [s["global_score"] for s in scores.values()]))
    image = Image.new("RGB", (1200, 780), "#f4f7fb")
    d = ImageDraw.Draw(image)
    d.text((22, 12), "Color feature distributions", font=font(28, True), fill="#14243a")
    d.text((22, 49), "All records | 20 equal-width bins | bars use log(1 + count)", font=font(17), fill="#50627a")
    import math
    for j, (name, values) in enumerate(fields):
        bins = [0] * 20
        for value in values:
            bins[min(19, int(value * 20))] += 1
        y = 90 + 225 * j
        d.text((22, y), name, font=font(20, True), fill="#14243a")
        ceiling = max(math.log1p(v) for v in bins) or 1
        for i, n in enumerate(bins):
            x = 75 + i * 54
            height = 150 * math.log1p(n) / ceiling
            d.rectangle((x, y + 180 - height, x + 44, y + 180), fill="#168499")
        for i in range(6):
            d.text((65 + i * 215, y + 183), f"{i / 5:.1f}", font=font(15), fill="#50627a")
    image.save(path)


def scatter(path, metrics, scores, flagged):
    image = Image.new("RGB", (1100, 690), "#f4f7fb")
    d = ImageDraw.Draw(image)
    d.text((24, 14), "Saturation and RGB clipping", font=font(28, True), fill="#14243a")
    d.text((24, 54), "Each point is one image. Orange marks the final screened records.",
           font=font(18), fill="#50627a")
    x0, y0, width, height = 88, 100, 960, 510
    for i in range(6):
        x, y = x0 + width * i / 5, y0 + height * (1 - i / 5)
        d.line((x, y0, x, y0 + height), fill="#d7e1eb")
        d.line((x0, y, x0 + width, y), fill="#d7e1eb")
        d.text((x - 14, y0 + height + 8), f"{i / 5:.1f}", font=font(15), fill="#50627a")
        d.text((24, y - 8), f"{i / 5:.1f}", font=font(15), fill="#50627a")
    for selected, color in ((False, "#a4b6c5"), (True, "#e56a28")):
        for ident, m in metrics.items():
            if (ident in flagged) == selected:
                x = x0 + width * m["high_saturation"]
                y = y0 + height * (1 - m["chroma_clipped"])
                radius = 4 if selected else 2
                d.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    d.text((390, 652), "High-saturation pixel fraction", font=font(18), fill="#14243a")
    d.text((100, 74), "Chromatically clipped pixel fraction", font=font(16), fill="#14243a")
    image.save(path)


def report(root, audit, forest, results, samples, judgments_file=None):
    metrics, pairs = load_audit(root, audit)
    scores = load_scores(forest, audit)
    if set(metrics) != set(scores):
        raise ValueError("Forest and audit IDs differ")
    if judgments_file:
        saved = json.loads(judgments_file.read_text(encoding="utf8"))
        if (saved["audit_run_sha256"] != file_hash(audit / "run.json")
                or saved["forest_run_sha256"] != file_hash(forest / "run.json")):
            raise ValueError("Visual judgments belong to a different run")
        judgments = saved["labels_by_image_id"]
    else:
        judgments = load_judgments(audit, forest, samples)
    if not set(judgments) <= set(metrics):
        raise ValueError("Visual sample IDs differ from the audit")
    rules = guarded_decisions(metrics, pairs)
    candidates = {"guarded_color": set(rules), "final_union": set(final_decisions(metrics, pairs, scores)),
                  "warm_clip_04": {i for i, m in metrics.items()
                                   if warm_guard(m) and m["warm_clipped"] >= EXTREME_WARM_CLIP},
                  "saturation_65": {i for i, m in metrics.items() if m["high_saturation"] >= .65},
                  "saturation_45": {i for i, m in metrics.items() if m["high_saturation"] >= .45}}
    for kind in ("global_rank", "source_rank"):
        for cutoff in (.90, .95, .975, .99, .995):
            candidates[f"{kind}_{cutoff}"] = {i for i, s in scores.items() if s[kind] >= cutoff}
    candidates["guarded_and_source_top_5pct"] = set(rules) & candidates["source_rank_0.95"]
    comparison = {}
    for name, flagged in candidates.items():
        viewed = Counter(judgments[i] for i in flagged if i in judgments)
        missed = Counter(label for i, label in judgments.items() if i not in flagged)
        comparison[name] = {"flagged": len(flagged), "viewed_flagged": dict(viewed),
                            "unviewed_flagged": len(flagged - judgments.keys()), "viewed_unflagged": dict(missed)}
    results.mkdir(parents=True, exist_ok=True)
    if not judgments_file:
        write_json(results / "visual_judgments.json", {
            "audit_run_sha256": file_hash(audit / "run.json"),
            "forest_run_sha256": file_hash(forest / "run.json"),
            "samples": [{"path": str(p), "sample_sha256": file_hash(p / "sample.json"),
                         "judgments_sha256": file_hash(p / "observer_labels.json")} for p in samples],
            "labels_by_image_id": judgments,
            "note": "Subjective AI thumbnail judgments used for threshold development. "
                    "These are not clinical labels or an independent test set."})
    output = {"records": len(metrics), "visual_judgments": dict(Counter(judgments.values())),
              "comparison": comparison,
              "limitations": "Thumbnail judgments are subjective and stratified, not a random gold standard. "
                             "Flagged counts do not establish augmentation or clinical quality."}
    write_json(results / "method_comparison.json", output)
    histogram(results / "color_distributions.png", metrics, scores)
    scatter(results / "saturation_vs_clipping.png", metrics, scores, set(final_decisions(metrics, pairs, scores)))
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--audit", type=Path, default=AUDIT)
    p.add_argument("--forest", type=Path, default=FOREST)
    p.add_argument("--results", type=Path, default=RESULTS)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--samples", type=Path, nargs="+")
    inputs.add_argument("--judgments", type=Path)
    args = p.parse_args()
    print(json.dumps(report(args.root, args.audit, args.forest, args.results,
                            args.samples, args.judgments), indent=2))


if __name__ == "__main__":
    main()
