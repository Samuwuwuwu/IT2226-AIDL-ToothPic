"""Reassign the experimental view after the independent photo-match audit.

Newly linked records stay together. Their separate boxes are preserved until
alignment can be verified, so this view may contain multiple records per photo.
"""

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from merge_dental_candidates import OUTPUT as ROOT
from audit_dental_pixel_quality import jsonl, write_json
from audit_roboflow_candidates import Union
from build_dental_pooled_splits import assign_pooled
from match_dental_photo_families import completed_prefix, file_hash
from merge_dental_candidates import write_lines


def grouping_link(pair):
    """Co-split geometrically verified links without transferring annotations."""
    return (pair["correlation"] >= .70 and pair["inliers"] >= 18
            and pair["inlier_fraction"] >= .35 and min(pair["overlap"]) >= .15
            and max(pair["overlap"]) >= .60)


def regroup(root, audit, output, seed):
    if output.exists():
        raise FileExistsError(output)
    quality = root / "quality.jsonl"
    run = json.loads((audit / "run.json").read_text(encoding="utf8"))
    if run["quality_sha256"] != file_hash(quality):
        raise ValueError("Photo audit does not match the input view")
    rows = sorted((r for s in ("train", "valid", "test") for r in jsonl(root / f"{s}.jsonl")),
                  key=lambda r: r["image_id"])
    index = {r["image_id"]: i for i, r in enumerate(rows)}
    if len(index) != len(rows):
        raise ValueError("Repeated image ID")
    manifest = [{"id": r["image_id"]} for r in rows]
    queries = audit / "queries.jsonl"
    if completed_prefix(queries, manifest) != len(rows):
        raise ValueError("Photo audit has not finished")
    union, previous = Union(len(rows)), {}
    for i, row in enumerate(rows):
        group = row["split_group_id"]
        union.join(i, previous.setdefault(group, i))
    old_groups = len(previous)
    for result in jsonl(queries):
        for pair in result["pairs"]:
            if grouping_link(pair):
                union.join(index[pair["query"]], index[pair["reference"]])
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[union.root(i)].append(row)
    units = []
    for members in groups.values():
        ids = "\n".join(r["image_id"] for r in members)
        group_id = "photo_" + hashlib.sha256(ids.encode()).hexdigest()[:24]
        units.append({"image_id": group_id, "primary_source": min(r["primary_source"] for r in members),
                      "annotations": [a for r in members for a in r["annotations"]]})
    assign_pooled(units, seed)
    assigned = []
    for unit, members in zip(units, groups.values(), strict=True):
        assigned.extend({**r, "split": unit["split"], "split_group_id": unit["image_id"],
                         "split_reason": "independent_photo_group"} for r in members)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=output.name + ".building-", dir=output.parent) as tmp:
        stage = Path(tmp) / "view"
        stage.mkdir()
        for split in ("train", "valid", "test"):
            write_lines(stage / f"{split}.jsonl", (r for r in assigned if r["split"] == split))
        write_lines(stage / "quality.jsonl", ({k: r[k] for k in ("image_id", "family_id", "split_group_id", "sha256",
                    "image_ref", "primary_source", "metrics", "flags", "split")} |
                    {"labels": sorted({a["target"] for a in r["annotations"]})} for r in assigned))
        counts = Counter(c for unit in units for c in {a["target"] for a in unit["annotations"]})
        summary = {"policy": "experimental_regrouped_candidates_v2", "records": len(rows),
                   "prior_split_groups": old_groups, "photo_groups": len(groups),
                   "groups_with_multiple_records": sum(len(g) > 1 for g in groups.values()),
                   "split_groups": dict(Counter(u["split"] for u in units)),
                   "split_records": dict(Counter(r["split"] for r in assigned)), "class_group_counts": dict(counts),
                   "note": "All geometrically verified links share a split. Separate records remain in a group; "
                           "their boxes were not automatically combined. Patient separation is unknown."}
        write_json(stage / "summary.json", summary)
        write_json(stage / "run.json", {"policy": summary["policy"], "seed": seed,
                   "script_sha256": file_hash(Path(__file__)), "parent_run_sha256": file_hash(root / "run.json"),
                   "parent_quality_sha256": file_hash(quality), "audit_sha256": file_hash(queries),
                   "outputs": {p.name: file_hash(p) for p in sorted(stage.iterdir())}})
        os.replace(stage, output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--audit", type=Path, default=Path("data/audits/dental_merged_photo_links_v1"))
    parser.add_argument("--output", type=Path, default=Path("data/splits/dental_family_candidate_grouped_v2"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(regroup(args.root, args.audit, args.output, args.seed), indent=2))


if __name__ == "__main__":
    main()
