"""Measure the locked dental manifest and replay its existing merge in memory."""

import argparse
import csv
import json
from pathlib import Path

from aidl_ml.detection import CLASSES
from aidl_ml.detection.box_consistency import (
    BoxCollector, SPLITS, augmentation_retention, geometry_holdout, source_scope_gaps,
)
from aidl_ml.detection.data import sha


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows for {path.name}")
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(manifest, lock_path, output, replace_report=False):
    if output.exists() and not replace_report:
        raise FileExistsError(f"Use a new report directory: {output}")
    lock = json.loads(lock_path.read_text(encoding="utf8"))
    digest = sha(manifest)
    if digest != lock["manifest_sha256"] or list(CLASSES) != lock["classes"]:
        raise ValueError("Manifest or class order differs from the official lock")
    if output.exists():
        previous = json.loads((output / "summary.json").read_text(encoding="utf8"))
        if previous["manifest_sha256"] != digest:
            raise ValueError("Existing report belongs to a different manifest")
    collector = BoxCollector()
    with manifest.open(encoding="utf8") as f:
        for line in f:
            collector.add(json.loads(line))
    for split in SPLITS:
        if collector.totals[split + "_images"] != lock["splits"][split]:
            raise ValueError(f"Image count differs from lock: {split}")
    output.mkdir(parents=True, exist_ok=replace_report)
    write_csv(output / "boxes.csv", collector.box_rows())
    write_csv(output / "agreement.csv", collector.pair_rows())
    write_csv(output / "geometry_actions.csv", collector.geometry_rows())
    write_csv(output / "photo_preprocessing.csv", collector.preprocessing_rows(CLASSES))
    label_rows = ({"split": split, "class": target, "source": source, "original_label": label,
                   "kind": kind, "mapping": mapping, **counts}
                  for (split, target, source, label, kind, mapping), counts in sorted(collector.labels.items()))
    write_csv(output / "evidence_labels.csv", label_rows)
    replay = {}
    for split, counts in sorted(collector.replay.items()):
        replay[split] = {"images": counts["images"], "changed_images": counts["changed_images"],
                         "removed_boxes": {c: counts["removed/" + str(i)] for i, c in enumerate(CLASSES)},
                         "added_boxes": {c: counts["added/" + str(i)] for i, c in enumerate(CLASSES)}}
    summary = {
        "manifest_sha256": digest,
        "classes": list(CLASSES),
        "totals": dict(collector.totals),
        "refined_merge_replay": replay,
        "training_repair_preview": {
            "images_changed": collector.repair_preview["images_changed"],
            "removed_coarse_boxes": {c: collector.repair_preview[c] for c in CLASSES},
        },
        "views": {
            "export": "Actual target boxes attributed to the source stored on each target, including pseudo labels.",
            "photo_primary": "Actual target boxes grouped by the selected photo's primary source.",
            "source_representative": "Recovered projected source evidence, one image per source and class per photo. Excludes school pseudo labels.",
        },
        "measures": {
            "area": "Fraction of the selected image covered by the box.",
            "sqrt_area": "Square root of the normalized area.",
            "aspect": "Longer divided by shorter side in original image pixels.",
            "short_px": "Shorter box side after scaling the image's longest side to 640 pixels.",
            "boxes_per_image": "Count among photos with at least one box in the row's view, class and source.",
            "agreement": "Same-region greedy matches and existing refined-merge broad-box rule on aligned evidence.",
            "geometry_actions": "Source boxes with multiple, one, or no smaller contained boxes from another source. Exact export counts compare serialized geometry, not clinical correctness.",
            "preprocessing": "Selected photo originality status from the locked manifest. Class columns count positive photos.",
        },
        "notes": [
            "All rows describe known positive labels. Missing labels are unknown.",
            "Sources can overlap on a photo. The ALL row counts the union of images.",
            "Replay uses recoverable manifest evidence and the existing refined merge. Differences need investigation before any label change.",
            "The coarse repair is a training-only in-memory preview. It retains removed boxes as linked evidence.",
            "Validation and test statistics are descriptive only. No labels, splits, models or locks were changed.",
        ],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps({"output": str(output), "totals": summary["totals"],
                      "training_repair_preview": summary["training_repair_preview"]}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/detection/dental_canonical/manifest.jsonl"))
    parser.add_argument("--lock", type=Path, default=Path("docs/data/dental_canonical_v1.lock.json"))
    parser.add_argument("--output", type=Path, default=Path("ml/results/dental_box_consistency"))
    parser.add_argument("--replace-report", action="store_true", help="Regenerate an existing report for the same lock")
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--geometry-holdout", action="store_true", help="Measure training source geometry only")
    study.add_argument("--scope-gaps", action="store_true", help="Measure missing in-scope source labels")
    study.add_argument("--augmentation-retention", action="store_true", help="Simulate training box retention")
    args = parser.parse_args()
    if args.geometry_holdout or args.scope_gaps or args.augmentation_retention:
        if args.output.exists():
            raise FileExistsError(args.output)
        lock = json.loads(args.lock.read_text(encoding="utf8"))
        digest = sha(args.manifest)
        if digest != lock["manifest_sha256"] or list(CLASSES) != lock["classes"]:
            raise ValueError("Manifest or class order differs from the official lock")
        with args.manifest.open(encoding="utf8") as stream:
            method = (geometry_holdout if args.geometry_holdout else
                      source_scope_gaps if args.scope_gaps else augmentation_retention)
            results = method(map(json.loads, stream))
        args.output.mkdir(parents=True)
        name = ("source_geometry_holdout" if args.geometry_holdout else
                "source_scope_gaps" if args.scope_gaps else "augmentation_retention")
        method = ("Leave one recorded source out; compare sequential union at IoU 0.5 with source medoid."
                  if args.geometry_holdout else
                  "Count in-scope classes found by another recorded source on the same training photo."
                  if args.scope_gaps else
                  "32 affine draws per box at scale 0.5 and 0.2, translate 0.1, 640px; YOLO box candidate filter.")
        (args.output / (name + ".json")).write_text(json.dumps({
            "manifest_sha256": digest, "split": "train",
            **({"classes": results} if args.geometry_holdout else {"results": results}), "method": method,
        }, indent=2) + "\n", encoding="utf8")
        print(json.dumps(results, indent=2))
        return
    run(args.manifest, args.lock, args.output, args.replace_report)


if __name__ == "__main__":
    main()
