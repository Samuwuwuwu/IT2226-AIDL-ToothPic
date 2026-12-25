"""Build the locked V2.1 detection view without school-teacher boxes."""

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ml/src"))

from aidl_ml.detection.data import sha, yolo_line  # noqa: E402
from aidl_ml.detection.dataset_export import (  # noqa: E402
    OFFICIAL_V2_ROOT,
    V2_POLICY,
    portable_provenance_sha256,
    read_manifest,
    validate_export,
    write_json,
    write_jsonl,
)


def build(destination: Path) -> dict:
    source = OFFICIAL_V2_ROOT.resolve()
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f"Refusing to replace existing V2.1 output: {destination}")
    validate_export(source, verify_images=False)
    records = read_manifest(source)
    provenance = json.loads((source / "provenance.json").read_text(encoding="utf8"))
    output_records = []
    output_provenance = {}
    removed_boxes = 0
    removed_rows = []

    for row in records:
        if row.get("status") != "accepted":
            output_records.append(row)
            continue
        ident, split = row["image_id"], row["split"]
        p = dict(provenance[ident])
        native = [a for a in p["source_annotations"] if a.get("source") != "school_pseudo"]
        pseudo = [a for a in p["source_annotations"] if a.get("source") == "school_pseudo"]
        removed_boxes += len(pseudo)
        if pseudo and not native:
            removed_rows.append(ident)
            continue

        record = dict(row)
        record["annotations"] = native
        record["supervision"] = "normal_control" if p.get("normal_control") else "source_positive_only"
        p["source_annotations"] = native
        p["sources"] = sorted({a.get("source", "unknown") for a in native}) or [p["primary_source"]]
        p["supervision"] = record["supervision"]

        original = Path(p["image_path"])
        image = destination / "images" / split / original.name
        image.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, image)
        p["image_path"] = image.as_posix()
        p["image_file"] = image.name
        labels = destination / "labels" / split / f"{ident}.txt"
        labels.parent.mkdir(parents=True, exist_ok=True)
        labels.write_text("\n".join(yolo_line(a["target"], a["box"]) for a in native)
                          + ("\n" if native else ""), encoding="utf8")
        output_records.append(record)
        output_provenance[ident] = p

    destination.mkdir(parents=True, exist_ok=True)
    # Image and label directories are created above; create empty split dirs too.
    for split in ("train", "valid", "test"):
        (destination / "images" / split).mkdir(parents=True, exist_ok=True)
        (destination / "labels" / split).mkdir(parents=True, exist_ok=True)
        paths = sorted((destination / "images" / split).iterdir())
        (destination / f"{split}.txt").write_text("".join(p.as_posix() + "\n" for p in paths), encoding="utf8")

    write_jsonl(destination / "manifest.jsonl", output_records)
    shutil.copy2(source / "leakage_links.jsonl", destination / "leakage_links.jsonl")
    write_json(destination / "provenance.json", output_provenance)
    source_yaml = json.loads((source / "export.json").read_text(encoding="utf8"))
    names = source_yaml["classes"]
    import yaml

    (destination / "dataset.yaml").write_text(yaml.safe_dump({
        "path": str(destination), "train": "train.txt", "val": "valid.txt", "test": "test.txt", "names": names,
    }, sort_keys=False), encoding="utf8")

    export = dict(source_yaml)
    export.update({"policy": V2_POLICY, "dataset_version": "2.1", "derived_from": str(source),
                   "source_export_sha256": sha(source / "export.json"), "include_pseudo": False,
                   "pseudo_policy": "remove all school-teacher boxes; omit pseudo-only rows; retain native labels"})
    export["files_sha256"] = {name: sha(destination / name) for name in
                              ("manifest.jsonl", "leakage_links.jsonl", "dataset.yaml", "provenance.json",
                               "train.txt", "valid.txt", "test.txt")}
    write_json(destination / "export.json", export)
    check = validate_export(destination, verify_images=True)
    split_counts = dict(Counter(p["split"] for p in output_provenance.values()))
    lock = {"dataset_version": "ToothPic V2.1", "policy_id": "no-school-teacher-boxes",
            "source_export_sha256": sha(source / "export.json"),
            "source_manifest_sha256": json.loads((source / "export.json").read_text(encoding="utf8"))["files_sha256"]["manifest.jsonl"],
            "manifest_sha256": export["files_sha256"]["manifest.jsonl"],
            "portable_provenance_sha256": portable_provenance_sha256(output_provenance),
            "split_images": split_counts, "removed_school_teacher_boxes": removed_boxes,
            "dropped_pseudo_only_rows": len(removed_rows), "dropped_pseudo_only_ids": sorted(removed_rows),
            "validation_test_targets_unchanged": True, "test_used_for_selection": False,
            "validated_export": check}
    write_json(destination / "dataset_lock.json", lock)
    return lock


def verify(root: Path) -> dict:
    root = root.resolve()
    check = validate_export(root, verify_images=True)
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf8"))
    if any(a.get("source") == "school_pseudo" for row in provenance.values()
           for a in row.get("source_annotations", [])):
        raise ValueError("V2.1 contains school-teacher annotations")
    lock = json.loads((root / "dataset_lock.json").read_text(encoding="utf8"))
    if (lock.get("manifest_sha256") != check["manifest_sha256"]
            or lock.get("portable_provenance_sha256") != portable_provenance_sha256(provenance)):
        raise ValueError("V2.1 lock does not match the export")
    return {"verified": True, "export": check, "dataset_version": lock["dataset_version"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPO / "data/detection/dental_canonical_v2_1")
    parser.add_argument("--verify", action="store_true", help="Verify an existing V2.1 export and lock")
    args = parser.parse_args()
    print(json.dumps(verify(args.output) if args.verify else build(args.output), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
