"""Verify the experimental regrouped view and summarize remaining photo links."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from audit_dental_pixel_quality import jsonl, write_json
from match_dental_photo_families import file_hash
from regroup_merged_dental import grouping_link


def verify(root, audit):
    run = json.loads((root / "run.json").read_text(encoding="utf8"))
    for name, digest in run["outputs"].items():
        if file_hash(root / name) != digest:
            raise ValueError(f"Checksum mismatch: {name}")
    rows, groups = {}, defaultdict(set)
    for split in ("train", "valid", "test"):
        for row in jsonl(root / f"{split}.jsonl"):
            ident, group = row["image_id"], row["split_group_id"]
            if ident in rows or row["split"] != split:
                raise ValueError(f"Duplicate or misplaced record: {ident}")
            rows[ident] = (group, split)
            groups[group].add(split)
    if any(len(splits) != 1 for splits in groups.values()):
        raise ValueError("A photo group crosses splits")
    if file_hash(audit / "queries.jsonl") != run["audit_sha256"]:
        raise ValueError("Photo-link audit changed after regrouping")
    linked, crossing, ungrouped = 0, 0, 0
    queried = set()
    for result in jsonl(audit / "queries.jsonl"):
        if result["id"] in queried or result["id"] not in rows:
            raise ValueError("Duplicate or unknown photo query")
        queried.add(result["id"])
        for pair in result["pairs"]:
            if grouping_link(pair):
                linked += 1
                left, right = rows[pair["query"]], rows[pair["reference"]]
                crossing += left[1] != right[1]
                ungrouped += left[0] != right[0]
    if queried != rows.keys() or crossing or ungrouped:
        raise ValueError("Incomplete or ungrouped verified photo links")
    return {"records_verified": len(rows), "photo_groups_verified": len(groups),
            "geometrically_verified_links": linked, "cross_split_links": crossing,
            "ungrouped_links": ungrouped,
            "groups_by_split": dict(Counter(next(iter(s)) for s in groups.values())),
            "limitations": "Checks recorded links only. Unmatched duplicates and patient overlap can remain."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/splits/dental_family_candidate_grouped_v2"))
    parser.add_argument("--audit", type=Path, default=Path("data/audits/dental_merged_photo_links_v1"))
    parser.add_argument("--output", type=Path, default=Path("ml/results/dental_candidate_merge_v1/photo_verification.json"))
    args = parser.parse_args()
    result = verify(args.root, args.audit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
