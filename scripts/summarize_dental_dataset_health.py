"""Summarize read-only health findings by photo group, source and class."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from audit_dental_dataset_health import OUTPUT as HEALTH, RESULTS, ROOT
from audit_dental_pixel_quality import font, jsonl, write_json
from match_dental_photo_families import file_hash


def summarize(root, health):
    run = json.loads((health / "run.json").read_text(encoding="utf8"))
    if run["parent_run_sha256"] != file_hash(root / "run.json"):
        raise ValueError("Health audit belongs to another split")
    if run["outputs"]["metrics.jsonl"] != file_hash(health / "metrics.jsonl"):
        raise ValueError("Health metrics changed")
    rows = [r for s in ("train", "valid", "test") for r in jsonl(root / f"{s}.jsonl")]
    metrics = {r["image_id"]: r for r in jsonl(health / "metrics.jsonl")}
    if set(metrics) != {r["image_id"] for r in rows}:
        raise ValueError("Health IDs differ from split IDs")
    groups = defaultdict(list)
    for r in rows:
        groups[r["split_group_id"]].append(r)
    flags = sorted({f for m in metrics.values() for f in m["flags"]})
    flag_summary = {}
    for flag in flags:
        has = lambda r: flag in metrics[r["image_id"]]["flags"]
        selected = [r for r in rows if has(r)]
        flag_summary[flag] = {
            "records": len(selected), "groups_touched": sum(any(map(has, g)) for g in groups.values()),
            "groups_all_flagged": sum(all(map(has, g)) for g in groups.values()),
            "by_split": dict(Counter(r["split"] for r in selected)),
            "by_primary_source": dict(Counter(r["primary_source"] for r in selected)),
            "by_class": dict(Counter(c for r in selected for c in {a["target"] for a in r["annotations"]})),
        }
    lineage = Counter()
    for r in rows:
        for a in r["annotations"]:
            lineage["output_boxes"] += 1
            lineage["boxes_without_merged_from"] += not bool(a.get("merged_from"))
            lineage["boxes_with_multiple_merged_from"] += len(a.get("merged_from", [])) > 1
            lineage["boxes_with_related_evidence"] += bool(a.get("related_evidence"))
            lineage["related_evidence_entries"] += len(a.get("related_evidence", []))
    grouped_sources = {g: {a["source"] for r in members for a in r["annotations"]} for g, members in groups.items()}
    split_crossings = sum(len({r["split"] for r in g}) > 1 for g in groups.values())
    return {"records": len(rows), "groups": len(groups), "flags": flag_summary,
            "lineage": dict(lineage), "groups_with_multiple_annotation_sources": sum(len(s) > 1 for s in grouped_sources.values()),
            "cross_split_group_count": split_crossings,
            "single_class_records": sum(len({a["target"] for a in r["annotations"]}) == 1 for r in rows),
            "multi_box_records": sum(len(r["annotations"]) > 1 for r in rows),
            "supervision": dict(Counter(r["supervision"] for r in rows)),
            "note": "Flags overlap and are review signals. Groups are inferred photo families, not patients. "
                    "No absence of a source label establishes a negative."}


def chart(path, report):
    flags = sorted(report["flags"].items(), key=lambda kv: -kv[1]["records"])
    im = Image.new("RGB", (1350, 160 + 65 * len(flags)), "#f4f7fb")
    d = ImageDraw.Draw(im)
    d.text((20, 12), "Dataset health flags", font=font(29, True), fill="#14243a")
    d.text((20, 52), "Image records, overlapping signals | dark: flagged records", font=font(18), fill="#50627a")
    maximum = max(v["records"] for _, v in flags)
    for i, (name, data) in enumerate(flags):
        y = 105 + i * 65
        d.text((20, y + 7), name.replace("_", " "), font=font(19, True), fill="#14243a")
        width = 840 * data["records"] / maximum
        d.rectangle((260, y, 260 + width, y + 25), fill="#168499")
        d.text((270 + width, y), f"{data['records']:,} ({100 * data['records'] / report['records']:.1f}%)",
               font=font(17), fill="#14243a")
    im.save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--health", type=Path, default=HEALTH)
    p.add_argument("--results", type=Path, default=RESULTS)
    args = p.parse_args()
    report = summarize(args.root, args.health)
    args.results.mkdir(parents=True, exist_ok=True)
    write_json(args.results / "group_summary.json", report)
    chart(args.results / "health_flags.png", report)
    print(json.dumps({k: report[k] for k in ("records", "groups", "lineage", "single_class_records",
                                             "multi_box_records", "cross_split_group_count")}, indent=2))


if __name__ == "__main__":
    main()
