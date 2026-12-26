"""Check the archived file inputs and SHA-256 values needed to rebuild a dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_inputs(export_path: Path, repo_root: Path = REPO) -> dict:
    export_path = export_path.resolve()
    export = json.loads(export_path.read_text(encoding="utf8"))
    recorded = export.get("input_sha256")
    if not isinstance(recorded, dict) or not recorded:
        raise ValueError(f"Export has no input_sha256 inventory: {export_path}")
    rows = []
    for relative, expected in sorted(recorded.items()):
        path = (repo_root / relative).resolve()
        if not path.is_relative_to(repo_root.resolve()):
            rows.append({"path": relative, "status": "invalid_path"})
        elif not path.is_file():
            rows.append({"path": relative, "status": "missing"})
        else:
            actual = sha256(path)
            rows.append({"path": relative, "status": "verified" if actual == expected else "hash_mismatch",
                         "expected_sha256": expected, "actual_sha256": actual})
    counts = {status: sum(row["status"] == status for row in rows)
              for status in ("verified", "missing", "hash_mismatch", "invalid_path")}
    sonata = None
    if export_path.parent.name in {"dental_canonical_v2", "dental_canonical_v2_1"}:
        inventory = repo_root / "data/detection/v2_working/manifest.jsonl"
        if inventory.is_file():
            checked = 0
            missing_images = missing_labels = changed_images = changed_labels = 0
            label_root = repo_root / "data/external/research_candidates/sonata_detection_95a4034/label"
            with inventory.open(encoding="utf8") as stream:
                for line in stream:
                    row = json.loads(line)
                    if row.get("source") != "sonata":
                        continue
                    checked += 1
                    image = (repo_root / row["image"]).resolve()
                    label = (label_root / Path(row["id"]).name).resolve()
                    if not image.is_relative_to(repo_root.resolve()) or not image.is_file():
                        missing_images += 1
                    elif sha256(image) != row.get("image_sha256"):
                        changed_images += 1
                    if not label.is_relative_to(repo_root.resolve()) or not label.is_file():
                        missing_labels += 1
                    elif sha256(label) != row.get("annotation_sha256"):
                        changed_labels += 1
            sonata = {"inventory": str(inventory), "required_image_and_label_pairs": checked,
                      "missing_images": missing_images, "missing_labels": missing_labels,
                      "changed_images": changed_images, "changed_labels": changed_labels,
                      "verified": checked > 0 and not any((missing_images, missing_labels,
                                                           changed_images, changed_labels))}
        else:
            sonata = {"inventory": str(inventory), "verified": False, "error": "inventory_missing"}
    sonata_ok = sonata is None or sonata.get("verified", False)
    return {"export": str(export_path), "dataset_version": export.get("dataset_version"),
            "manifest_sha256": export.get("files_sha256", {}).get("manifest.jsonl"),
            "total_inputs": len(rows), "counts": counts, "inputs": rows,
            "source_files_not_individually_hashed": {"sonata": sonata} if sonata is not None else {},
            "rebuild_inputs_complete": counts["missing"] == 0 and counts["hash_mismatch"] == 0
            and counts["invalid_path"] == 0 and sonata_ok}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path,
                        default=REPO / "data/detection/dental_canonical_v2/export.json",
                        help="V1 or V2 export.json with its recorded input_sha256 inventory")
    parser.add_argument("--root", type=Path, default=REPO,
                        help="Repository root used to resolve recorded relative paths")
    args = parser.parse_args()
    result = audit_inputs(args.export, args.root)
    print(json.dumps(result, indent=2))
    return 0 if result["rebuild_inputs_complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
