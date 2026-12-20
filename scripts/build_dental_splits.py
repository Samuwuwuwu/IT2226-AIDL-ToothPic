"""Build family-safe candidate detection splits and compare training samples."""

import argparse
import collections
import hashlib
import json
import math
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path

from build_dental_registry import DEFAULT_OUTPUT as REGISTRY, PRIORITY, TARGETS as REGISTRY_TARGETS

SPLITS = ("train", "valid", "test")
FRACTIONS = (.8, .1, .1)
DEFAULT_OUTPUT = Path("data/splits/dental_family_v2")
VERSION = 2
EXCLUDED_TARGETS = ("erythroplakia", "leukoplakia", "lichen_planus")
TARGETS = tuple(t for t in REGISTRY_TARGETS if t not in EXCLUDED_TARGETS)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stable_number(seed, value):
    return int.from_bytes(hashlib.sha256(f"{seed}|{value}".encode()).digest(), "big")


def normalize_split(value):
    value = str(value or "").strip().lower()
    value = {"val": "valid", "validation": "valid", "training": "train",
             "testing": "test"}.get(value, value)
    if value and value not in SPLITS:
        raise ValueError(f"Unknown source split {value!r}")
    return value


def allocate_counts(n, fractions=FRACTIONS):
    exact = [n * f for f in fractions]
    counts = [math.floor(x) for x in exact]
    for i in sorted(range(len(exact)), key=lambda i: (-(exact[i] - counts[i]), i))[:n - sum(counts)]:
        counts[i] += 1
    return counts


def read_families(registry):
    families, seen_ids, hashes = [], set(), {}
    with (registry / "manifest.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            image_id = row["image_id"]
            if image_id in seen_ids:
                raise ValueError(f"Duplicate family ID {image_id}")
            seen_ids.add(image_id)
            memberships = collections.defaultdict(set)
            source_splits = {}
            for evidence in row["evidence"]:
                image_hash = evidence["sha256"]
                previous = hashes.setdefault(image_hash, image_id)
                if previous != image_id:
                    raise ValueError(f"Exact image hash crosses families {previous} and {image_id}")
                source, name = evidence["source"], evidence["name"]
                split = normalize_split(evidence.get("split"))
                memberships[source].add(split or "unspecified")
                source_splits[source, name] = split or None
            selected, pseudo = [], []
            for annotation in row["annotations"]:
                if annotation["target"] not in REGISTRY_TARGETS:
                    continue
                source = annotation["source"]
                original_source = "school" if source == "school_pseudo" else source
                key = original_source, annotation["source_image"]
                if key not in source_splits:
                    raise ValueError(f"Missing annotation source for {image_id}: {key}")
                box = annotation["box"]
                if (len(box) != 4 or not all(math.isfinite(v) for v in box)
                        or not 0 <= box[0] < box[2] <= 1 or not 0 <= box[1] < box[3] <= 1):
                    raise ValueError(f"Invalid box for {image_id}")
                item = {k: annotation[k] for k in ("target", "box", "source", "source_image", "kind")}
                item.update({k: annotation[k] for k in ("original_label", "mapping", "annotation_ref")
                             if k in annotation})
                item["source_split"] = source_splits[key]
                (pseudo if source == "school_pseudo" else selected).append(item)
            sources = {a["source"] for a in selected}
            owner = min(sources, key=lambda s: (PRIORITY[s], s)) if sources else None
            families.append({
                "image_id": image_id, "sha256": row["sha256"], "image_ref": row["image_ref"],
                "memberships": {s: sorted(v) for s, v in sorted(memberships.items())},
                "primary_source": owner, "annotations": selected, "pseudo_annotations": pseudo,
            })
    return sorted(families, key=lambda r: r["image_id"])


def assign_families(families, seed):
    """Protect supplied holdouts, then stratify remaining positive families."""
    pending = collections.defaultdict(list)
    for family in families:
        supplied = {s for values in family["memberships"].values() for s in values}
        if "test" in supplied:
            split, reason = "test", "source_test"
        elif "valid" in supplied:
            split, reason = "valid", "source_valid"
        elif family["pseudo_annotations"] and not family["annotations"]:
            split, reason = "train", "pseudo_only"
        elif "train" in supplied and not family["annotations"]:
            split, reason = "train", "source_train_unlabelled"
        else:
            targets = tuple(sorted({a["target"] for a in family["annotations"]}))
            source = family["primary_source"] or "+".join(family["memberships"])
            origin = "source_train" if "train" in supplied else "unsplit"
            pending[origin, source, targets].append(family)
            continue
        family["split"], family["split_reason"] = split, reason
    for (origin, _, _), members in pending.items():
        members.sort(key=lambda r: (stable_number(seed, r["image_id"]), r["image_id"]))
        offset = 0
        for split, count in zip(SPLITS, allocate_counts(len(members))):
            for family in members[offset:offset + count]:
                family["split"], family["split_reason"] = split, "stratified_" + origin
            offset += count
    return families


def apply_target_scope(families):
    """Keep the original split assignment and mark removed findings as ignored."""
    for family in families:
        all_annotations = family["annotations"] + family["pseudo_annotations"]
        family["ignored_annotations"] = [a for a in all_annotations if a["target"] in EXCLUDED_TARGETS]
        family["annotations"] = [a for a in family["annotations"] if a["target"] in TARGETS]
        family["pseudo_annotations"] = [a for a in family["pseudo_annotations"] if a["target"] in TARGETS]
        sources = {a["source"] for a in family["annotations"]}
        family["primary_source"] = min(sources, key=lambda s: (PRIORITY[s], s)) if sources else None
    return families


def prepare_families(registry, seed):
    # Keep the original ten-finding strata so removing targets never moves a photo.
    return apply_target_scope(assign_families(read_families(registry), seed))


def summarize_members(members):
    counts, boxes, primary, source_families = (collections.Counter() for _ in range(4))
    by_class_source = collections.defaultdict(collections.Counter)
    for family in members:
        anns = family["annotations"]
        targets = {a["target"] for a in anns}
        counts.update(targets)
        boxes.update(a["target"] for a in anns)
        if family["primary_source"]:
            primary[family["primary_source"]] += 1
        sources = {a["source"] for a in anns}
        source_families.update(sources)
        for target, source in {(a["target"], a["source"]) for a in anns}:
            by_class_source[target][source] += 1
    five = ("caries", "calculus", "hypodontia", "mouth_ulcer", "tooth_discoloration")
    values = [counts[t] for t in five]
    return {
        "families": len(members), "class_families": dict(counts), "class_boxes": dict(boxes),
        "primary_sources": dict(primary), "source_families": dict(source_families),
        "class_by_source_families": {k: dict(v) for k, v in by_class_source.items()},
        "caries_family_share": round(counts["caries"] / len(members), 6) if members else 0,
        "caries_box_share": round(boxes["caries"] / sum(boxes.values()), 6) if boxes else 0,
        "five_class_family_ratio": round(max(values) / min(values), 3) if min(values) else None,
    }


def sqrt_quotas(sizes, budget):
    """Allocate a fixed budget by square root of source size, without replacement."""
    if any(n <= 0 for n in sizes.values()) or not 0 <= budget <= sum(sizes.values()):
        raise ValueError("Invalid source sizes or sample budget")
    quotas = {s: 0 for s in sizes}
    active, left = dict(sizes), budget
    while active and left:
        total = sum(math.sqrt(n) for n in active.values())
        shares = {s: left * math.sqrt(n) / total for s, n in active.items()}
        saturated = [s for s, n in active.items() if shares[s] >= n]
        if saturated:
            for s in sorted(saturated):
                quotas[s] = active.pop(s)
                left -= quotas[s]
            continue
        for s in active:
            quotas[s] = math.floor(shares[s])
        remaining = left - sum(quotas[s] for s in active)
        for s in sorted(active, key=lambda s: (-(shares[s] - quotas[s]), s))[:remaining]:
            quotas[s] += 1
        left = 0
    if sum(quotas.values()) != budget:
        raise ValueError("Invalid sample budget")
    return quotas


def sampling_plans(train, seed):
    by_source = collections.defaultdict(list)
    for family in train:
        by_source[family["primary_source"]].append(family)
    sizes = {s: len(v) for s, v in by_source.items()}
    if not sizes:
        return {}
    cap = sorted(sizes.values())[len(sizes) // 2]
    cap_quotas = {s: min(n, cap) for s, n in sizes.items()}
    budget = sum(cap_quotas.values())
    order = lambda f: (stable_number(seed, f["image_id"]), f["image_id"])

    def select_sources(quotas):
        return sorted((f for s, members in by_source.items()
                       for f in sorted(members, key=order)[:quotas[s]]), key=order)

    frequencies = collections.Counter(t for f in train for t in {a["target"] for a in f["annotations"]})

    def class_order(f):
        targets = {a["target"] for a in f["annotations"]}
        weight = sum(1 / math.sqrt(frequencies[t]) for t in targets) / len(targets)
        uniform = (stable_number(seed, f["image_id"]) + 1) / (2**256 + 1)
        return -math.log(uniform) / weight, f["image_id"]

    return {
        "merged": sorted(train, key=order)[:budget],
        "source_cap": select_sources(cap_quotas),
        "source_sqrt": select_sources(sqrt_quotas(sizes, budget)),
        "class_tempered": sorted(train, key=class_order)[:budget],
    }


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")


def split_record(family, pseudo=False):
    record = {"image_id": family["image_id"], "sha256": family["sha256"],
            "image_ref": family["image_ref"], "primary_source": family["primary_source"],
            "supervision": "pseudo" if pseudo else "source_positive_only",
            "annotations": family["pseudo_annotations" if pseudo else "annotations"]}
    if family["ignored_annotations"]:
        record["ignored_regions"] = [
            {"box": a["box"], "reason": "out_of_scope", "source": a["source"]}
            for a in family["ignored_annotations"]
        ]
    return record


def build(registry, output, seed):
    if output.exists():
        raise FileExistsError(f"Output already exists at {output}. Verify it or choose a new directory.")
    manifest_hash = digest(registry / "manifest.jsonl")
    families = prepare_families(registry, seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=output.name + ".building-", dir=output.parent))
    summary = {"version": VERSION, "seed": seed, "registry_sha256": manifest_hash,
               "targets": list(TARGETS), "excluded_targets": list(EXCLUDED_TARGETS),
               "allocation_fractions": dict(zip(SPLITS, FRACTIONS)),
               "assignment_policy": "preserve original ten-finding photo assignments; exclude out-of-scope targets",
               "splits": {}, "sampling": {}}
    assignments = []
    for f in families:
        assignments.append({k: f[k] for k in ("image_id", "sha256", "split", "split_reason",
                                              "memberships", "primary_source")} | {
            "source_positive": bool(f["annotations"]), "pseudo": bool(f["pseudo_annotations"]),
            "out_of_scope": bool(f["ignored_annotations"])})
    write_jsonl(stage / "assignments.jsonl", assignments)
    for split in SPLITS:
        members = [f for f in families if f["split"] == split]
        positive = [f for f in members if f["annotations"]]
        write_jsonl(stage / (split + ".jsonl"), (split_record(f) for f in positive))
        origins = collections.defaultdict(list)
        for family in positive:
            origins[family["split_reason"]].append(family)
        summary["splits"][split] = {
            "assigned_families": len(members), "source_positive": summarize_members(positive),
            "positive_by_origin": {
                origin: {"families": len(group), "class_families": dict(collections.Counter(
                    target for f in group for target in {a["target"] for a in f["annotations"]}))}
                for origin, group in sorted(origins.items())
            },
            "pseudo_only": sum(bool(f["pseudo_annotations"]) and not f["annotations"] for f in members),
            "out_of_scope_only": sum(bool(f["ignored_annotations"]) and not f["annotations"]
                                     and not f["pseudo_annotations"] for f in members),
            "no_selected_targets": sum(not f["annotations"] and not f["pseudo_annotations"]
                                       and not f["ignored_annotations"] for f in members),
        }
    pseudo_train = [f for f in families if f["split"] == "train" and f["pseudo_annotations"]]
    write_jsonl(stage / "train_pseudo.jsonl", (split_record(f, pseudo=True) for f in pseudo_train))
    train = [f for f in families if f["split"] == "train" and f["annotations"]]
    plans = sampling_plans(train, seed)
    summary["sampling"]["full_merged"] = summarize_members(train)
    for name, sample in plans.items():
        ids = sorted(f["image_id"] for f in sample)
        (stage / ("train_" + name + "_ids.txt")).write_text("\n".join(ids) + "\n", encoding="utf-8")
        summary["sampling"][name] = summarize_members(sample)
    summary["assignment_reasons"] = dict(collections.Counter(f["split_reason"] for f in families))
    write_json(stage / "summary.json", summary)
    files = {p.name: digest(p) for p in sorted(stage.iterdir()) if p.is_file()}
    write_json(stage / "run.json", {"version": VERSION, "seed": seed, "registry": registry.as_posix(),
                                   "registry_sha256": manifest_hash, "script_sha256": digest(Path(__file__)),
                                   "files_sha256": files})
    os.replace(stage, output)
    return summary


def verify_image_refs(families):
    """Read the retained images through ImageStore and verify their hashes."""
    from aidl_ml.datasets.manifest import ImageStore

    with ExitStack() as stack:
        stores = {}
        for family in families:
            ref = family["image_ref"]
            path = ref["path"]
            if path not in stores:
                stores[path] = stack.enter_context(ImageStore(Path(path)))
            with stores[path].open(ref["member"]) as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != family["sha256"]:
                raise ValueError(f"Image hash mismatch for {family['image_id']}")


def verify(registry, output, verify_images=False):
    run = json.loads((output / "run.json").read_text(encoding="utf-8"))
    if run["version"] != VERSION or digest(registry / "manifest.jsonl") != run["registry_sha256"]:
        raise ValueError("Registry or split version changed")
    if digest(Path(__file__)) != run["script_sha256"]:
        raise ValueError("Split builder changed since this run")
    for name, expected in run["files_sha256"].items():
        if digest(output / name) != expected:
            raise ValueError(f"Output checksum mismatch: {name}")
    assignments = {}
    with (output / "assignments.jsonl").open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            if row["image_id"] in assignments or row["split"] not in SPLITS:
                raise ValueError("Duplicate ID or invalid split")
            supplied = {s for values in row["memberships"].values() for s in values}
            expected = "test" if "test" in supplied else "valid" if "valid" in supplied else None
            if expected and row["split"] != expected:
                raise ValueError("A source holdout moved into another split")
            assignments[row["image_id"]] = row
    families = prepare_families(registry, run["seed"])
    if set(assignments) != {f["image_id"] for f in families}:
        raise ValueError("Assignment coverage mismatch")
    for family in families:
        assigned = assignments[family["image_id"]]
        if any(assigned[k] != family[k] for k in
               ("memberships", "sha256", "split", "split_reason", "primary_source")):
            raise ValueError("Assignment provenance mismatch")
        if assigned["source_positive"] != bool(family["annotations"]) or assigned["pseudo"] != bool(family["pseudo_annotations"]):
            raise ValueError("Assignment supervision mismatch")
        if assigned["out_of_scope"] != bool(family["ignored_annotations"]):
            raise ValueError("Assignment scope mismatch")
    by_id = {f["image_id"]: f for f in families}
    for split in SPLITS:
        seen = set()
        with (output / (split + ".jsonl")).open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                image_id = row["image_id"]
                if image_id in seen or assignments[image_id]["split"] != split or not row["annotations"]:
                    raise ValueError("Split overlap or invalid positive record")
                if any(a["source"] == "school_pseudo" for a in row["annotations"]):
                    raise ValueError("Pseudo-label in source-only split")
                if row != split_record(by_id[image_id]):
                    raise ValueError("Split record differs from registry")
                seen.add(image_id)
        if seen != {i for i, a in assignments.items() if a["split"] == split and a["source_positive"]}:
            raise ValueError("Missing source-positive records")
    with (output / "train_pseudo.jsonl").open(encoding="utf-8") as stream:
        pseudo_rows = list(map(json.loads, stream))
    expected_pseudo = [split_record(f, pseudo=True) for f in families
                       if f["split"] == "train" and f["pseudo_annotations"]]
    if pseudo_rows != expected_pseudo:
        raise ValueError("Pseudo-label records differ from training assignments")
    train = [f for f in families if f["split"] == "train" and f["annotations"]]
    for name, sample in sampling_plans(train, run["seed"]).items():
        actual = (output / ("train_" + name + "_ids.txt")).read_text(encoding="utf-8").splitlines()
        if actual != sorted(f["image_id"] for f in sample):
            raise ValueError(f"Sampling plan mismatch: {name}")
    if verify_images:
        verify_image_refs(families)
    return len(families)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--verify-images", action="store_true", help="Also read and hash every retained image")
    parser.add_argument("--summary", type=Path, help="Optional shareable aggregate JSON path")
    args = parser.parse_args()
    if args.verify_images and not args.verify:
        parser.error("--verify-images requires --verify")
    if args.verify:
        print(f"Verified {verify(args.registry, args.output, args.verify_images):,} families")
        return
    result = build(args.registry, args.output, args.seed)
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.summary, result)
    print(f"Built {args.output} with {sum(s['assigned_families'] for s in result['splits'].values()):,} families")


if __name__ == "__main__":
    main()
