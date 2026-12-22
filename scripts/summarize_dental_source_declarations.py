"""Compare selected photo provenance with the pinned source declarations."""

import argparse
import csv
import json
import zipfile
from collections import Counter
from pathlib import Path

from aidl_ml.detection.data import sha
from dental_dataset_inputs import ARCHIVES, DECLARATIONS, NEW_SOURCES, candidate_archive


def declarations(export):
    hashes = export["input_sha256"]

    def verify(path):
        if sha(path) != hashes.get(path.as_posix()):
            raise ValueError(f"Source input differs from the frozen export: {path}")

    verify(DECLARATIONS)
    saved = json.loads(DECLARATIONS.read_text(encoding="utf8"))["sources"]
    result = {source: data.get("published_preprocessing", []) for source, data in saved.items()}
    for source in sorted({*ARCHIVES, *NEW_SOURCES}):
        path = candidate_archive(source)
        verify(path)
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if not name.endswith("README.roboflow.txt"):
                    continue
                lines = archive.read(name).decode("utf8", "replace").splitlines()
                start = next((i for i, line in enumerate(lines)
                              if "The following pre-processing" in line or "The following augmentation" in line
                              or "No image augmentation" in line), len(lines))
                result[source] = [line.strip() for line in lines[start:]
                                  if line.strip().startswith("*") or "augmentation" in line.lower()]
                break
    return result


def flags(lines):
    text = " ".join(lines).lower()
    return {"declared_stretch": "resize" in text and "stretch" in text,
            "declared_fit": "resize" in text and "fit" in text,
            "declared_contrast": "contrast" in text,
            "declared_rotation": "rotation" in text,
            "declared_no_augmentation": "no image augmentation" in text}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("ml/results/dental_box_consistency"))
    parser.add_argument("--export", type=Path, default=Path("data/detection/dental_canonical/export.json"))
    args = parser.parse_args()
    export = json.loads(args.export.read_text(encoding="utf8"))
    summary = json.loads((args.report / "summary.json").read_text(encoding="utf8"))
    if export["files_sha256"]["manifest.jsonl"] != summary["manifest_sha256"]:
        raise ValueError("Report and frozen export differ")
    published = declarations(export)
    with (args.report / "photo_preprocessing.csv").open(encoding="utf8", newline="") as f:
        photos = list(csv.DictReader(f))
    rows, counts = [], Counter()
    for photo in photos:
        lines = published.get(photo["photo_source"], [])
        status = flags(lines)
        rows.append({**photo, **status, "published_preprocessing": " | ".join(lines)})
        if photo["split"] == "train" and photo["originality"] == "unverified":
            category = ("declared_stretch" if status["declared_stretch"] else
                        "declared_contrast" if status["declared_contrast"] else "other_or_missing")
            counts[category] += int(photo["photos"])
    with (args.report / "source_preprocessing.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"unverified_training_photos_by_source_declaration": counts}, indent=2))


if __name__ == "__main__":
    main()
