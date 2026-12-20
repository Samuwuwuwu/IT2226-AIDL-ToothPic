"""Audit the local registry without opening dental images or running models."""

import argparse
import collections
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np

from build_dental_registry import DEFAULT_OUTPUT, TARGETS, canonical_class, project_boxes


def split_name(value):
    name = str(value or "").strip().lower()
    return {"training": "train", "validation": "valid", "val": "valid",
            "testing": "test"}.get(name, name)


def percentile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lo, hi = math.floor(position), math.ceil(position)
    return round(values[lo] + (values[hi] - values[lo]) * (position - lo), 6)


def analyze(rows):
    families = 0
    target_counts = collections.Counter()
    box_counts = collections.Counter()
    pseudo_counts = collections.Counter()
    areas = collections.defaultdict(list)
    source_splits = collections.defaultdict(collections.Counter)
    source_conflicts = collections.Counter()
    split_combinations = collections.Counter()
    class_pairs = collections.Counter()
    target_multiplicity = collections.Counter()
    alternate_sources = collections.Counter()
    school = collections.defaultdict(collections.Counter)
    school_families = school_with_source = 0
    no_target = no_spatial = train_test = train_holdout = 0
    for row in rows:
        families += 1
        boxes = row["annotations"]
        targets = {a["target"] for a in boxes if a["target"] in TARGETS}
        target_counts.update(targets)
        target_multiplicity[len(targets)] += 1
        class_pairs.update(" + ".join(p) for p in combinations(sorted(targets), 2))
        no_target += not targets
        no_spatial += not boxes
        for target in {a["target"] for a in boxes if a["source"] == "school_pseudo"}:
            if target in TARGETS:
                pseudo_counts[target] += 1
        for a in boxes:
            if a["target"] not in TARGETS:
                continue
            target = a["target"]
            box_counts[target] += 1
            x1, y1, x2, y2 = a["box"]
            areas[target].append((x2 - x1) * (y2 - y1))

        splits_by_source = collections.defaultdict(set)
        available = collections.defaultdict(set)
        school_entries = []
        for e in row["evidence"]:
            split = split_name(e.get("split"))
            source_splits[e["source"]][split or "unspecified"] += 1
            if split:
                splits_by_source[e["source"]].add(split)
            if e["source"] == "school":
                school_entries.append(e)
            else:
                for a in e["projected"]:
                    if a["target"] in TARGETS:
                        available[a["target"]].add(e["source"])
        for target, sources in available.items():
            if len(sources) > 1:
                alternate_sources[target] += 1
        all_splits = set().union(*splits_by_source.values()) if splits_by_source else set()
        split_combinations[" + ".join(sorted(all_splits)) or "unspecified"] += 1
        train_test += {"train", "test"} <= all_splits
        train_holdout += "train" in all_splits and bool({"valid", "test"} & all_splits)
        for source, splits in splits_by_source.items():
            if len(splits) > 1:
                source_conflicts[source] += 1

        if school_entries:
            school_families += 1
            downloaded = [a for a in boxes if a["source"] != "school_pseudo"]
            if downloaded:
                school_with_source += 1
            for e in school_entries:
                folder = e.get("folder_label") or "unknown"
                target, _ = canonical_class(folder)
                inverse = np.linalg.inv(np.asarray(e["to_canonical"]))
                visible = [a for a in downloaded if project_boxes([a], inverse) is not None]
                tally = school[folder]
                tally["entries"] += 1
                if not visible:
                    tally["no_downloaded_box"] += 1
                elif any(a["target"] == target for a in visible):
                    tally["same_folder_target"] += 1
                else:
                    tally["other_label_only"] += 1
                if visible:
                    exact = any(other["source"] != "school" and other["sha256"] == e["sha256"]
                                and other["projected"] for other in row["evidence"])
                    tally["has_exact_source" if exact else "visual_match_only"] += 1
    return {
        "families": families,
        "selected_families": dict(target_counts),
        "selected_boxes": dict(box_counts),
        "selected_pseudo_families": dict(pseudo_counts),
        "box_area_fraction_percentiles": {
            t: {str(p): percentile(v, p / 100) for p in (10, 50, 90)}
            for t, v in areas.items()
        },
        "source_entry_splits": {k: dict(v) for k, v in source_splits.items()},
        "within_source_split_conflict_families": dict(source_conflicts),
        "family_split_combinations": dict(split_combinations),
        "train_test_conflict_families": train_test,
        "train_vs_valid_or_test_conflict_families": train_holdout,
        "multi_source_target_families": dict(alternate_sources),
        "target_count_per_family": dict(target_multiplicity),
        "target_pair_families": dict(class_pairs),
        "families_without_target": no_target,
        "families_without_selected_boxes": no_spatial,
        "school_families": school_families,
        "school_families_with_downloaded_boxes": school_with_source,
        "school_entries_by_folder": {k: dict(v) for k, v in school.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.registry / "analysis.json"
    with (args.registry / "manifest.jsonl").open(encoding="utf-8") as stream:
        result = analyze(map(json.loads, stream))
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Audited {result['families']:,} families to {output}")


if __name__ == "__main__":
    main()
