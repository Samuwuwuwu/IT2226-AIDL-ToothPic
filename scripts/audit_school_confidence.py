"""Summarize saved ToothVLM scores and policy decisions without running inference."""

import argparse
import collections
import json
from pathlib import Path
from xml.sax.saxutils import escape

from audit_dental_registry import percentile
from build_dental_registry import render_chart_png


def analyze(rows):
    scores = collections.defaultdict(lambda: collections.defaultdict(list))
    reasons = collections.defaultdict(collections.Counter)
    statuses = collections.Counter()
    high_rejected = collections.Counter()
    images = 0
    for row in rows:
        images += 1
        statuses[row["qwen"]["result"]["status"]] += 1
        proposals = row["toothvlm"]["result"]
        decisions = row["pseudo_decisions"]
        if len(decisions) != len(proposals):
            raise ValueError(f"Decision count mismatch for {row['image_id']}")
        seen = set()
        for decision in decisions:
            index = decision["proposal_index"]
            if index in seen or not 0 <= index < len(proposals):
                raise ValueError(f"Invalid proposal index for {row['image_id']}")
            seen.add(index)
            proposal = proposals[index]
            target, score = proposal["canonical_class"], float(proposal["score"])
            outcome = "accepted" if decision["accepted"] else "rejected"
            scores[target]["all"].append(score)
            scores[target][outcome].append(score)
            if outcome == "rejected":
                reasons[target].update(decision["reasons"])
                if score >= .8:
                    high_rejected[target] += 1
    return {
        "images": images,
        "qwen_status": dict(statuses),
        "classes": {
            target: {
                outcome: {
                    "count": len(values),
                    "p10": percentile(values, .1),
                    "p50": percentile(values, .5),
                    "p90": percentile(values, .9),
                }
                for outcome, values in outcomes.items()
            }
            for target, outcomes in scores.items()
        },
        "rejection_reasons": {k: dict(v) for k, v in reasons.items()},
        "rejected_at_or_above_0_8": dict(high_rejected),
    }


def save_chart(path, result):
    """Plot the 10th, 50th and 90th score percentiles for each policy outcome."""
    names = {"calculus": "Calculus", "caries": "Caries", "mouth_ulcer": "Mouth ulcer",
             "tooth_discoloration": "Tooth discoloration"}
    colors = {"all": "#3b82f6", "accepted": "#16a34a", "rejected": "#d97706"}
    classes = [t for t in names if t in result["classes"]]
    classes += sorted(set(result["classes"]) - set(classes))
    width, left, plot, top, group = 1080, 320, 680, 133, 94
    height = top + group * len(classes) + 83
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        '<g font-family="Arial, sans-serif" fill="#172033">',
        '<text x="24" y="35" font-size="24" font-weight="bold">School ToothVLM confidence</text>',
        '<text x="24" y="62" font-size="15">Saved proposal scores by class and policy outcome</text>',
        '<text x="24" y="84" font-size="13">Bars show the 10th to 90th percentiles. Dark marks show the median.</text>',
    ]
    for tick in range(6):
        x = left + plot * tick / 5
        parts.append(f'<path d="M{x:.1f} 116 V{top + group * len(classes)}" stroke="#e2e8f0"/>')
        parts.append(f'<text x="{x:.1f}" y="109" font-size="12" text-anchor="middle">{tick / 5:.1f}</text>')
    for i, target in enumerate(classes):
        y = top + i * group
        parts.append(f'<text x="24" y="{y + 15}" font-size="16" font-weight="bold">{escape(names.get(target, target))}</text>')
        for j, outcome in enumerate(colors):
            values = result["classes"][target].get(outcome)
            if not values:
                continue
            yy = y + j * 24
            parts.append(f'<text x="215" y="{yy + 13}" font-size="13">{outcome.title()}</text>')
            x = left + plot * values["p10"]
            end = left + plot * values["p90"]
            median = left + plot * values["p50"]
            parts.append(f'<rect x="{x:.2f}" y="{yy + 2}" width="{max(1, end - x):.2f}" height="13" fill="{colors[outcome]}"/>')
            parts.append(f'<rect x="{median - 1.5:.2f}" y="{yy}" width="3" height="17" fill="#172033"/>')
    parts.append(f'<text x="24" y="{height - 39}" font-size="13">Scores are uncalibrated. Acceptance also depends on media, geometry, consistency and duplicates.</text>')
    parts.append(f'<text x="24" y="{height - 18}" font-size="13">Counts and exact percentiles are in school_confidence_analysis.json.</text>')
    parts.append("</g></svg>")
    svg = "\n".join(parts) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(svg, encoding="utf-8")
    render_chart_png(path.with_suffix(".png"), svg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joined", type=Path, default=Path(
        "data/annotations/school_teacher_full_v1/final/joined.jsonl"))
    parser.add_argument("--output", type=Path, default=Path(
        "data/curated/dental_registry_v1/school_confidence_analysis.json"))
    parser.add_argument("--chart", type=Path, help="Optional SVG and PNG confidence chart")
    args = parser.parse_args()
    with args.joined.open(encoding="utf-8") as stream:
        result = analyze(map(json.loads, stream))
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.chart:
        save_chart(args.chart, result)
    print(f"Audited {result['images']:,} school images to {args.output}")


if __name__ == "__main__":
    main()
