"""Summarize candidate overlap against the active split at photo-family level."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from audit_roboflow_candidates import CLASSES, agreement, font, load_lines, project_boxes


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf8")


def summarize(matches, registry, families, split, include_sources=None):
    old = sorted(load_lines(registry), key=lambda r: r["image_id"])
    family_of = {image: row["family_id"] for row in load_lines(families) for image in row["members"]}
    if set(family_of) != {row["image_id"] for row in old}:
        raise ValueError("Photo-family map does not cover exactly the registry")
    active, baseline, source_families = {}, defaultdict(set), defaultdict(set)
    class_required, source_required = defaultdict(set), defaultdict(set)
    split_images, family_partitions = Counter(), defaultdict(set)
    for partition in ("train", "valid", "test"):
        for row in load_lines(split / f"{partition}.jsonl"):
            image = row["image_id"]
            if image in active:
                raise ValueError("Repeated active image")
            active[image] = row["annotations"]
            family = family_of[image]
            family_partitions[family].add(partition)
            for label in {a["target"] for a in row["annotations"]} & set(CLASSES):
                baseline[family].add(label)
                split_images[label] += 1
            for a in row["annotations"]:
                if a["target"] in CLASSES:
                    source_families[(a["source"], a["target"])].add(family)
                    class_required[(a["source"], a["target"], family)].add(image)
                    source_required[(a["source"], family)].add(image)

    rows = load_lines(matches)
    if any(row["candidate_index"] != i for i, row in enumerate(rows)):
        raise ValueError("Candidate indices are not contiguous")
    parents = list(range(len(rows)))

    def root(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for i, row in enumerate(rows):
        for link in row["candidate_links"]:
            a, b = root(i), root(link["index"])
            parents[max(a, b)] = min(a, b)
    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[root(i)].append(i)

    order = list(dict.fromkeys(row["source"] for row in rows
                               if include_sources is None or row["source"] in include_sources))
    order_index = {source: i for i, source in enumerate(order)}
    additions = defaultdict(set)
    new_groups, withheld, ambiguous = 0, 0, 0
    for members in groups.values():
        selected_members = [i for i in members if rows[i]["source"] in order_index]
        if not selected_members:
            continue
        linked = {family_of[old[rows[i]["registry"]["index"]]["image_id"]]
                  for i in members if rows[i]["registry"]}
        active_links = linked & baseline.keys()
        if len(active_links) > 1:
            ambiguous += 1
            continue
        if linked and not active_links:
            withheld += 1
            continue
        if active_links:
            key = ("active", next(iter(active_links)))
        else:
            key = ("new", min(members))
            new_groups += 1
        for i in selected_members:
            for a in rows[i]["boxes"]:
                additions[key].add((a["target"], rows[i]["source"]))

    potential, attributed = Counter(), {source: Counter() for source in order}
    for (kind, key), labels in additions.items():
        known = baseline[key] if kind == "active" else set()
        for label in {label for label, _ in labels} - known:
            source = min((s for c, s in labels if c == label), key=order_index.get)
            potential[label] += 1
            attributed[source][label] += 1

    # Compare only when the transform targets the actual active representative.
    # A hit in a family member with different geometry cannot establish box agreement.
    coverage = defaultdict(lambda: {"location": set(), "iou50": set(), "all_iou50": set()})
    complete_class, complete_source, any_source = defaultdict(set), defaultdict(set), defaultdict(set)
    for row in rows:
        if row["source"] not in order_index:
            continue
        reg = row["registry"]
        if not reg or reg["transform"] is None:
            continue
        image = old[reg["index"]]["image_id"]
        if image not in active:
            continue
        projected = []
        for box in row["boxes"]:
            projected.extend(project_boxes([box], np.asarray(reg["transform"])) or [])
        reference = [a for a in active[image] if a["target"] in CLASSES]
        hits = agreement(projected, reference)
        totals = Counter((a["source"], a["target"]) for a in reference)
        matched = Counter((a["reference_source"], a["target"]) for a in hits if a["iou"] >= .5)
        family = family_of[image]
        for hit in hits:
            key = (row["source"], hit["reference_source"], hit["target"])
            any_source[(row["source"], hit["reference_source"])].add(family)
            if hit["containment"] >= .5:
                coverage[key]["location"].add(family)
            if hit["iou"] >= .5:
                coverage[key]["iou50"].add(family)
        for (source, label), count in matched.items():
            if count == totals[(source, label)]:
                complete_class[(row["source"], source, label, family)].add(image)
        for source in {source for source, _ in totals}:
            if sum(n for (s, _), n in matched.items() if s == source) == sum(
                n for (s, _), n in totals.items() if s == source
            ):
                complete_source[(row["source"], source, family)].add(image)

    for (candidate, source, label, family), images in complete_class.items():
        if class_required[(source, label, family)] <= images:
            coverage[(candidate, source, label)]["all_iou50"].add(family)
    source_swaps = []
    for (candidate, source), families_with_hits in any_source.items():
        required = {family for s, family in source_required if s == source}
        full = sum(source_required[(source, family)] <= complete_source[(candidate, source, family)]
                   for family in families_with_hits)
        source_swaps.append({"candidate": candidate, "existing_source": source,
                             "existing_families": len(required), "any_overlap_families": len(families_with_hits),
                             "all_boxes_iou50_families": full})
    source_swaps.sort(key=lambda x: (-x["all_boxes_iou50_families"], -x["any_overlap_families"], x["candidate"]))

    before = Counter(label for labels in baseline.values() for label in labels)
    swaps = [{"candidate": candidate, "existing_source": source, "class": label,
              "existing_families": len(source_families[(source, label)]),
              "location_families": len(v["location"]), "iou50_families": len(v["iou50"]),
              "all_iou50_families": len(v["all_iou50"])}
             for (candidate, source, label), v in coverage.items()]
    swaps.sort(key=lambda x: (-x["all_iou50_families"], -x["iou50_families"], x["candidate"]))
    return {"active_images": len(active), "active_photo_families": len(baseline),
            "families_crossing_active_splits": sum(len(parts) > 1 for parts in family_partitions.values()),
            "split_combinations": dict(Counter("/".join(sorted(parts)) for parts in family_partitions.values())),
            "active_image_class_counts": dict(split_images), "before": dict(before),
            "potential_additions": dict(potential),
            "hypothetical_after": {c: before[c] + potential[c] for c in CLASSES},
            "additions_by_source_in_export_order": {s: dict(v) for s, v in attributed.items()},
            "unlinked_candidate_groups": new_groups, "linked_inactive_groups_withheld": withheld,
            "ambiguous_active_family_groups_withheld": ambiguous, "replacement_coverage": swaps,
            "source_replacement_coverage": source_swaps,
            "method": "One class per detected photo family in the active filtered split. Candidate links are "
                      "heuristic. New classes are attributed in export order. Linked inactive and ambiguous "
                      "groups are withheld. Coverage requires a transform to the active representative; "
                      "all_iou50 requires all reference boxes for that source/class in every active "
                      "representative of the family to match a candidate image at IoU >= 0.5. "
                      "Counts are evidence for review, not automatic replacements."}


def draw_balance(output, report, name="family_balance_before_after.png", subtitle="All exports"):
    canvas = Image.new("RGB", (1200, 655), "#f8fafc")
    draw = ImageDraw.Draw(canvas)
    heading, regular, small = font(25), font(16), font(13)
    draw.text((25, 16), "Active split: potential class coverage by photo family", font=heading, fill="#0f172a")
    draw.text((25, 53), f"{subtitle} | provisional additions | linked inactive groups withheld",
              font=regular, fill="#475569")
    maximum = max(report["hypothetical_after"].values()) or 1
    left, width = 235, 850
    for i, label in enumerate(CLASSES):
        y = 100 + 68 * i
        before, after = report["before"].get(label, 0), report["hypothetical_after"][label]
        b, a = width * before / maximum, width * after / maximum
        draw.text((25, y + 5), label.replace("_", " "), font=regular, fill="#0f172a")
        draw.rectangle((left, y, left + b, y + 19), fill="#64748b")
        draw.rectangle((left, y + 23, left + b, y + 42), fill="#64748b")
        if a > b:
            draw.rectangle((left + b, y + 23, left + a, y + 42), fill="#16a34a")
        draw.text((min(left + b + 5, 1125), y), str(before), font=small, fill="#0f172a")
        draw.text((min(left + a + 5, 1125), y + 23), f"{after} (+{after-before})", font=small, fill="#0f172a")
    draw.rectangle((25, 604, 43, 619), fill="#64748b")
    draw.text((50, 602), "Current families", font=small, fill="#334155")
    draw.rectangle((250, 604, 268, 619), fill="#16a34a")
    draw.text((275, 602), "Potential new class coverage", font=small, fill="#334155")
    canvas.save(output / name)


def draw_coverage(output, report):
    rows = [r for r in report["replacement_coverage"] if r["existing_families"] >= 10][:12]
    canvas = Image.new("RGB", (1260, 150 + max(1, len(rows)) * 55), "#f8fafc")
    draw = ImageDraw.Draw(canvas)
    heading, regular, small = font(25), font(16), font(13)
    draw.text((20, 14), "Candidate coverage of current source annotations", font=heading, fill="#0f172a")
    draw.text((20, 50), "Top pairs by complete IoU 0.5 coverage | active photo families | evidence only",
              font=regular, fill="#475569")
    for i, row in enumerate(rows):
        y = 92 + i * 55
        name = f'{row["candidate"]} -> {row["existing_source"]}'.replace("_", " ")
        draw.text((20, y), name[:48], font=regular, fill="#0f172a")
        draw.text((20, y + 22), row["class"].replace("_", " "), font=small, fill="#475569")
        x, width, total = 420, 620, row["existing_families"]
        complete, any_iou, location = row["all_iou50_families"], row["iou50_families"], row["location_families"]
        draw.rectangle((x, y + 5, x + width, y + 25), fill="#e2e8f0")
        for count, shade in ((location, "#f59e0b"), (any_iou, "#60a5fa"), (complete, "#1d4ed8")):
            if count:
                draw.rectangle((x, y + 5, x + width * count / total, y + 25), fill=shade)
        draw.text((1055, y + 5), f"{complete} / {total}", font=small, fill="#0f172a")
    y = canvas.height - 42
    for x, shade, label in ((20, "#1d4ed8", "All boxes IoU >= 0.5"), (240, "#60a5fa", "Some boxes IoU >= 0.5"),
                            (490, "#f59e0b", "Location overlap only"), (720, "#e2e8f0", "No verified coverage")):
        draw.rectangle((x, y, x + 16, y + 14), fill=shade)
        draw.text((x + 22, y - 2), label, font=small, fill="#334155")
    canvas.save(output / "replacement_coverage.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", type=Path, default=Path("data/audits/roboflow_candidate_final_v3/matches.jsonl"))
    parser.add_argument("--registry", type=Path, default=Path("data/curated/dental_registry_v1/manifest.jsonl"))
    parser.add_argument("--families", type=Path, default=Path("data/audits/dental_photo_families_v1/families.jsonl"))
    parser.add_argument("--split", type=Path, default=Path("data/splits/dental_family_agreement_v1"))
    parser.add_argument("--output", type=Path, default=Path("ml/results/roboflow_candidate_audit_v3"))
    parser.add_argument("--include-sources", nargs="+", help="Create a named shortlist scenario")
    parser.add_argument("--scenario-name", default="shortlist")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.scenario_name not in {"shortlist"}:
        parser.error("Only the shortlist scenario name is supported")
    result = summarize(args.matches, args.registry, args.families, args.split, args.include_sources)
    if args.include_sources:
        result["included_sources"] = args.include_sources
        write_json(args.output / "shortlist_summary.json", result)
        draw_balance(args.output, result, "shortlist_balance.png", "Shortlist scenario")
    else:
        write_json(args.output / "family_summary.json", result)
        draw_balance(args.output, result)
        draw_coverage(args.output, result)
    print(json.dumps({k: result[k] for k in ("active_photo_families", "before", "potential_additions",
                                             "hypothetical_after")}, indent=2))


if __name__ == "__main__":
    main()
