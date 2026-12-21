"""Compare the experimental merged view with its input and summarize provenance."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from audit_dental_pixel_quality import font, jsonl, write_json
from audit_roboflow_candidates import CLASSES
from merge_dental_candidates import ALLOWED, BASE, FAMILIES, MATCHES, OUTPUT, REGISTRY, Union, lines


def summarize(root):
    family_of = {i: g["family_id"] for g in jsonl(FAMILIES) for i in g["members"]}
    before = defaultdict(set)
    for split in ("train", "valid", "test"):
        for row in jsonl(BASE / f"{split}.jsonl"):
            before[family_of[row["image_id"]]].update(a["target"] for a in row["annotations"] if a["target"] in CLASSES)
    rows, split_of, hashes = [], {}, set()
    for split in ("train", "valid", "test"):
        for row in jsonl(root / f"{split}.jsonl"):
            group = row["split_group_id"]
            if row["split"] != split or split_of.setdefault(group, split) != split:
                raise ValueError("A split group crosses partitions")
            if row["sha256"] in hashes:
                raise ValueError("Repeated representative hash")
            hashes.add(row["sha256"])
            for a in row["annotations"]:
                x1, y1, x2, y2 = a["box"]
                if a["target"] not in CLASSES or not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                    raise ValueError("Invalid class or box")
            rows.append(row)
    after = {r["family_id"]: {a["target"] for a in r["annotations"]} for r in rows}
    if len(after) != len(rows):
        raise ValueError("Repeated family")
    excluded = {r["family_id"]: r["reason"] for r in jsonl(root / "excluded.jsonl")}
    class_counts = lambda d: dict(Counter(c for labels in d.values() for c in labels))
    source_counts = defaultdict(Counter)
    for row in rows:
        for source, label in {(a["source"], a["target"]) for a in row["annotations"]}:
            source_counts[source][label] += 1
    result = {"before_families": len(before), "after_families": len(after),
              "before": class_counts(before), "after": class_counts(after),
              "new_families": len(after.keys() - before.keys()),
              "new_family_labels": class_counts({k: after[k] for k in after.keys() - before.keys()}),
              "added_labels_on_existing_families": class_counts({k: after[k] - before[k] for k in after.keys() & before.keys()}),
              "removed_labels_on_existing_families": class_counts({k: before[k] - after[k] for k in after.keys() & before.keys()}),
              "lost_families_by_reason": dict(Counter(excluded.get(k, "other") for k in before.keys() - after.keys())),
              "lost_labels_by_reason": dict(Counter(f"{excluded.get(k, 'other')}/{c}" for k in before.keys() - after.keys() for c in before[k])),
              "source_class_families": {s: dict(v) for s, v in source_counts.items()},
              "split_counts": dict(Counter(r["split"] for r in rows)), "split_groups": len(split_of),
              "note": "Counts are photo-family/class pairs. Source counts can overlap. "
                      "Candidate links and source labels are heuristic. The rebuilt test is not independent of earlier runs."}
    return result


def chart(path, report, grouped=False):
    im = Image.new("RGB", (1420, 740), "#f4f7fb")
    d = ImageDraw.Draw(im)
    d.text((24, 14), "Source annotation merge by finding", font=font(31, True), fill="#14243a")
    subtitle = ("Photo groups with a finding | counts overlap across classes" if grouped else
                "Photo families with a finding | counts overlap across classes")
    d.text((24, 58), subtitle, font=font(17), fill="#50627a")
    maximum = max(1, *report["before"].values(), *report["after"].values())
    for i, label in enumerate(CLASSES):
        y = 106 + 82 * i
        d.text((22, y + 10), label.replace("_", " "), font=font(18, True), fill="#14243a")
        for j, (key, color) in enumerate((("before", "#64748b"), ("after", "#168499"))):
            n = report[key].get(label, 0)
            width = 900 * n / maximum
            yy = y + j * 26
            d.rectangle((250, yy, 250 + width, yy + 19), fill=color)
            d.text((258 + width, yy), f"{n:,}", font=font(16), fill="#14243a")
    for x, name, color in ((24, "Before", "#64748b"), (180, "Merged", "#168499")):
        d.rectangle((x, 700, x + 18, 716), fill=color)
        d.text((x + 25, 697), name, font=font(16), fill="#14243a")
    im.save(path)


def grouped_comparison(root):
    """Compare on the new grouping, keeping excluded old families as separate units."""
    family_of = {i: g["family_id"] for g in jsonl(FAMILIES) for i in g["members"]}
    original = defaultdict(set)
    for split in ("train", "valid", "test"):
        for row in jsonl(BASE / f"{split}.jsonl"):
            original[family_of[row["image_id"]]].update(
                a["target"] for a in row["annotations"] if a["target"] in CLASSES)
    rows = [r for s in ("train", "valid", "test") for r in jsonl(root / f"{s}.jsonl")]
    old_to_group = {r["family_id"]: r["split_group_id"] for r in rows if r["family_id"] in original}
    before, after, provenance, by_split = defaultdict(set), defaultdict(set), defaultdict(set), defaultdict(set)
    for family, labels in original.items():
        # Excluded original families have no representative in the new photo audit.
        before[old_to_group.get(family, "unmapped_" + family)].update(labels)
    for row in rows:
        group = row["split_group_id"]
        for ann in row["annotations"]:
            label = ann["target"]
            after[group].add(label)
            provenance[ann["source"], label].add(group)
            by_split[row["split"], label].add(group)
    counts = lambda groups: dict(Counter(c for labels in groups.values() for c in labels))
    return {"before_groups": len(before), "after_groups": len(after), "before": counts(before),
            "after": counts(after), "new_groups": len(after.keys() - before.keys()),
            "removed_groups": len(before.keys() - after.keys()),
            "new_group_labels": counts({k: after[k] for k in after.keys() - before.keys()}),
            "added_labels_on_existing_groups": counts({k: after[k] - before[k] for k in after.keys() & before.keys()}),
            "removed_labels": counts({k: labels - after.get(k, set()) for k, labels in before.items()}),
            "source_class_groups": {f"{s}/{c}": len(g) for (s, c), g in sorted(provenance.items())},
            "split_class_groups": {f"{s}/{c}": len(g) for (s, c), g in sorted(by_split.items())},
            "note": "Photo groups are counted once per class. Original families linked in the new audit "
                    "are combined for comparison. Excluded original families lack new links and remain "
                    "separate. Source counts can overlap. These are heuristic photo groups, not patients."}


def selection_funnel(root):
    """Count candidate groups at each decision before final photo regrouping."""
    registry = sorted(lines(REGISTRY), key=lambda r: r["image_id"])
    family = {i: g["family_id"] for g in lines(FAMILIES) for i in g["members"]}
    active = {family[r["image_id"]] for s in ("train", "valid", "test")
              for r in jsonl(BASE / f"{s}.jsonl")}
    candidates = list(lines(MATCHES))
    union = Union(len(candidates))
    for i, row in enumerate(candidates):
        for link in row["candidate_links"]:
            union.join(i, link["index"])
    groups = defaultdict(list)
    for i in range(len(candidates)):
        groups[union.root(i)].append(i)
    funnel, sources = Counter(), defaultdict(Counter)
    for indices in groups.values():
        selected = [i for i in indices if any(a["target"] in ALLOWED.get(candidates[i]["source"], set())
                                                for a in candidates[i]["boxes"])]
        if not selected:
            funnel["no_selected_source_or_class"] += 1
            continue
        linked = {family[registry[candidates[i]["registry"]["index"]]["image_id"]]
                  for i in indices if candidates[i]["registry"] is not None}
        kind = ("multiple_registry_families" if len(linked) > 1 else
                "linked_inactive" if linked and not linked & active else
                "linked_active" if linked else "no_registry_link")
        funnel[kind] += 1
        for source in {candidates[i]["source"] for i in selected}:
            sources[source][kind] += 1
    retained = {r["family_id"]: r for s in ("train", "valid", "test") for r in jsonl(root / f"{s}.jsonl")}
    evidence = Counter()
    for row in jsonl(root / "evidence.jsonl"):
        if row["candidate_index"] is None or row["family_id"] not in retained:
            continue
        if not row["projected"]:
            evidence["unprojected_candidate_records_on_retained_families"] += 1
            continue
        chosen = retained[row["family_id"]]["class_sources"]
        for label in row["targets"]:
            if label in chosen and chosen[label] != row["source"]:
                evidence["projected_candidate_class_observations_with_another_source_selected"] += 1
    return {"candidate_records": len(candidates), "candidate_groups": len(groups),
            "groups_by_selection": dict(funnel), "source_group_counts": dict(sources),
            "retained_family_evidence": dict(evidence),
            "note": "Groups are heuristic and source counts can overlap. Linked groups may add classes "
                    "without adding photos. Evidence counts are observations, not unique lesions."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--grouped-root", type=Path)
    parser.add_argument("--results", type=Path, default=Path("ml/results/dental_candidate_merge_v1"))
    args = parser.parse_args()
    result = summarize(args.root)
    args.results.mkdir(parents=True, exist_ok=True)
    if args.grouped_root:
        write_json(args.results / "pre_link_merge_summary.json", result)
        write_json(args.results / "selection_funnel.json", selection_funnel(args.root))
        grouped = grouped_comparison(args.grouped_root)
        write_json(args.results / "grouped_comparison.json", grouped)
        chart(args.results / "grouped_balance.png", grouped, grouped=True)
    else:
        write_json(args.results / "merge_summary.json", result)
        chart(args.results / "merge_balance.png", result)
    print(json.dumps({k: result[k] for k in ("before_families", "after_families", "new_families", "before", "after")}, indent=2))


if __name__ == "__main__":
    main()
