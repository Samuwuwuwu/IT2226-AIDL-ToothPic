"""Build a pooled 80/10/10 alternative for the seven active dental findings.

Original source splits are retained as metadata. This policy can put original
source test images in training, so source test scores are no longer independent.
"""

import argparse
import collections
import json
import os
import tempfile
from pathlib import Path

from build_dental_splits import (
    FRACTIONS, REGISTRY, SPLITS, TARGETS, EXCLUDED_TARGETS, allocate_counts,
    apply_target_scope, digest, read_families, sampling_plans, split_record,
    stable_number, summarize_members, verify_image_refs, write_json, write_jsonl,
)

OUTPUT = Path("data/splits/dental_family_v3")
VERSION = 3


def stratified_counts(sizes):
    """Round each stratum while meeting the exact overall split totals."""
    counts = {key: allocate_counts(n) for key, n in sizes.items()}
    desired = allocate_counts(sum(sizes.values()))
    actual = [sum(c[i] for c in counts.values()) for i in range(3)]
    while actual != desired:
        choices = []
        for key, n in sizes.items():
            c = counts[key]
            for donor in range(3):
                if actual[donor] <= desired[donor] or c[donor] == 0:
                    continue
                for receiver in range(3):
                    if actual[receiver] >= desired[receiver]:
                        continue
                    before = (c[donor] - n * FRACTIONS[donor]) ** 2 + (c[receiver] - n * FRACTIONS[receiver]) ** 2
                    after = (c[donor] - 1 - n * FRACTIONS[donor]) ** 2 + (c[receiver] + 1 - n * FRACTIONS[receiver]) ** 2
                    choices.append((round(after - before, 12), key, donor, receiver))
        if not choices:
            raise ValueError("Cannot reconcile stratified split totals")
        _, key, donor, receiver = min(choices)
        counts[key][donor] -= 1
        counts[key][receiver] += 1
        actual[donor] -= 1
        actual[receiver] += 1
    return counts


def assign_pooled(families, seed):
    strata = collections.defaultdict(list)
    for family in families:
        if family.get("normal_control"):
            strata[family["primary_source"], ("normal_control",)].append(family)
        elif family["annotations"]:
            targets = tuple(sorted({a["target"] for a in family["annotations"]}))
            strata[family["primary_source"], targets].append(family)
        else:
            family["split"] = "train" if family["pseudo_annotations"] else "unused"
            family["split_reason"] = "pseudo_only" if family["pseudo_annotations"] else "no_active_source_boxes"
    counts = stratified_counts({key: len(group) for key, group in strata.items()})
    for key, group in strata.items():
        group.sort(key=lambda f: (stable_number(seed, f["image_id"]), f["image_id"]))
        offset = 0
        for split, n in zip(SPLITS, counts[key]):
            for family in group[offset:offset + n]:
                family["split"] = split
                family["split_reason"] = "pooled_stratified"
            offset += n
    return families


def prepare(registry, seed):
    return assign_pooled(apply_target_scope(read_families(registry)), seed)


def holdout_movement(families):
    result = collections.defaultdict(collections.Counter)
    for family in families:
        if not family["annotations"]:
            continue
        for source, splits in family["memberships"].items():
            for original in ("valid", "test"):
                if original in splits:
                    result[source + ":" + original][family["split"]] += 1
    return {k: dict(v) for k, v in sorted(result.items())}


def build(registry, output, seed):
    if output.exists():
        raise FileExistsError(f"Output already exists at {output}. Verify it or choose a new directory.")
    registry_hash = digest(registry / "manifest.jsonl")
    families = prepare(registry, seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=output.name + ".building-", dir=output.parent))
    summary = {
        "version": VERSION, "seed": seed, "registry_sha256": registry_hash,
        "targets": list(TARGETS), "excluded_targets": list(EXCLUDED_TARGETS),
        "policy": "pooled_80_10_10", "source_holdout_movement": holdout_movement(families),
        "splits": {}, "sampling": {},
    }
    write_jsonl(stage / "assignments.jsonl", (
        {k: f[k] for k in ("image_id", "sha256", "split", "split_reason", "memberships", "primary_source")}
        | {"source_positive": bool(f["annotations"]), "pseudo": bool(f["pseudo_annotations"]),
           "out_of_scope": bool(f["ignored_annotations"])} for f in families))
    for split in SPLITS:
        positive = [f for f in families if f["split"] == split and f["annotations"]]
        write_jsonl(stage / (split + ".jsonl"), (split_record(f) for f in positive))
        summary["splits"][split] = summarize_members(positive)
    pseudo = [f for f in families if f["split"] == "train" and f["pseudo_annotations"]]
    write_jsonl(stage / "train_pseudo.jsonl", (split_record(f, pseudo=True) for f in pseudo))
    summary["pseudo_train_families"] = len(pseudo)
    summary["unused_families"] = sum(f["split"] == "unused" for f in families)
    train = [f for f in families if f["split"] == "train" and f["annotations"]]
    summary["sampling"]["full_merged"] = summarize_members(train)
    for name, sample in sampling_plans(train, seed).items():
        (stage / ("train_" + name + "_ids.txt")).write_text(
            "\n".join(sorted(f["image_id"] for f in sample)) + "\n", encoding="utf-8")
        summary["sampling"][name] = summarize_members(sample)
    write_json(stage / "summary.json", summary)
    files = {p.name: digest(p) for p in sorted(stage.iterdir()) if p.is_file()}
    write_json(stage / "run.json", {
        "version": VERSION, "seed": seed, "registry_sha256": registry_hash,
        "script_sha256": digest(Path(__file__)),
        "shared_builder_sha256": digest(Path(__file__).with_name("build_dental_splits.py")),
        "files_sha256": files,
    })
    os.replace(stage, output)
    return summary


def verify(registry, output, verify_images=False):
    run = json.loads((output / "run.json").read_text(encoding="utf-8"))
    if (run["version"] != VERSION or run["registry_sha256"] != digest(registry / "manifest.jsonl")
            or run["script_sha256"] != digest(Path(__file__))
            or run["shared_builder_sha256"] != digest(Path(__file__).with_name("build_dental_splits.py"))):
        raise ValueError("Registry or split builder changed")
    for name, expected in run["files_sha256"].items():
        if digest(output / name) != expected:
            raise ValueError(f"Output checksum mismatch: {name}")
    families = prepare(registry, run["seed"])
    with (output / "assignments.jsonl").open(encoding="utf-8") as stream:
        assignments = list(map(json.loads, stream))
    if len(assignments) != len(families):
        raise ValueError("Assignment count mismatch")
    for row, family in zip(assignments, families):
        if (any(row[k] != family[k] for k in
                ("image_id", "sha256", "split", "split_reason", "memberships", "primary_source"))
                or row["source_positive"] != bool(family["annotations"])
                or row["pseudo"] != bool(family["pseudo_annotations"])
                or row["out_of_scope"] != bool(family["ignored_annotations"])):
            raise ValueError("Assignment mismatch")
    positive_count = sum(bool(f["annotations"]) for f in families)
    expected_counts = allocate_counts(positive_count)
    for split, count in zip(SPLITS, expected_counts):
        expected = [split_record(f) for f in families if f["split"] == split and f["annotations"]]
        if len(expected) != count:
            raise ValueError("Pooled split ratio mismatch")
        with (output / (split + ".jsonl")).open(encoding="utf-8") as stream:
            if list(map(json.loads, stream)) != expected:
                raise ValueError(f"Split records differ: {split}")
    with (output / "train_pseudo.jsonl").open(encoding="utf-8") as stream:
        expected = [split_record(f, pseudo=True) for f in families
                    if f["split"] == "train" and f["pseudo_annotations"]]
        if list(map(json.loads, stream)) != expected:
            raise ValueError("Pseudo-label records differ")
    train = [f for f in families if f["split"] == "train" and f["annotations"]]
    for name, sample in sampling_plans(train, run["seed"]).items():
        actual = (output / ("train_" + name + "_ids.txt")).read_text(encoding="utf-8").splitlines()
        if actual != sorted(f["image_id"] for f in sample):
            raise ValueError(f"Sampling plan mismatch: {name}")
    if verify_images:
        verify_image_refs(families)
    return positive_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--verify-images", action="store_true")
    args = parser.parse_args()
    if args.verify_images and not args.verify:
        parser.error("--verify-images requires --verify")
    if args.verify:
        print(f"Verified {verify(args.registry, args.output, args.verify_images):,} source-positive photos")
        return
    summary = build(args.registry, args.output, args.seed)
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.summary, summary)
    print("Built " + str(args.output) + " with " +
          ", ".join(f"{s} {summary['splits'][s]['families']:,}" for s in SPLITS))


if __name__ == "__main__":
    main()
