"""Summarize known within-source copies and published preprocessing for the view."""

import argparse
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def declarations(metadata, exports):
    result = {}
    with zipfile.ZipFile(metadata) as archive:
        for name in archive.namelist():
            if name.endswith("/README.roboflow.txt"):
                result[name.split("/")[0]] = archive.read(name).decode("utf8", "replace")
    for source, path in exports.items():
        if not path.exists():
            continue
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if name.endswith("README.roboflow.txt"):
                    result[source] = archive.read(name).decode("utf8", "replace")
                    break
    selected = {}
    for source, text in result.items():
        start = text.find("The following pre-processing")
        if start < 0:
            start = text.find("The following augmentation")
        lines = text[start:].splitlines() if start >= 0 else []
        selected[source] = [line.strip() for line in lines
                            if line.strip().startswith("*") or "augmentation" in line.lower()]
    return selected


def summarize(view, registry, metadata, exports):
    active = set(json.loads((view / "provenance.json").read_text(encoding="utf8")))
    corners = np.array([[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1], [.5, .5, 1.]]).T
    stats = defaultdict(Counter)
    with registry.open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            if row["image_id"] not in active:
                continue
            groups = defaultdict(list)
            for e in row["evidence"]:
                if e["source"] != "school":
                    groups[e["source"]].append(e)
            for source, members in groups.items():
                c = stats[source]
                c["members"] += len(members)
                c["families"] += 1
                c["extra_members"] += len(members) - 1
                if len(members) < 2:
                    continue
                c["repeated_families"] += 1
                c["original_split_crossing_families"] += len({e["split"] for e in members if e["split"]}) > 1
                first = members[0]
                inverse = np.linalg.inv(np.asarray(first["to_canonical"]))
                for e in members[1:]:
                    if e["sha256"] == first["sha256"]:
                        continue
                    relative = inverse @ np.asarray(e["to_canonical"])
                    projected = relative @ corners
                    projected = projected[:2] / projected[2:]
                    if np.linalg.norm(projected - corners[:2], axis=0).max() > .03:
                        c["geometrically_transformed_families"] += 1
                        break
    published = declarations(metadata, exports)
    return {"scope": "Current agreement view across all splits. Counts overlap across sources.",
            "geometry_rule": "A known same-source family has a nonidentical member whose relative transform "
                             "moves a corner or center by more than 3% of normalized image coordinates.",
            "limitations": "Known registry matches only. Geometry alone cannot prove how a copy was created.",
            "sources": {s: {**dict(c), "published_preprocessing": published.get(s, [])}
                        for s, c in sorted(stats.items())}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--view", type=Path, default=Path("data/detection/v3_family_agreement"))
    parser.add_argument("--registry", type=Path, default=Path("data/curated/dental_registry_v1/manifest.jsonl"))
    parser.add_argument("--metadata", type=Path, default=Path("data/curated/dental_registry_v1/source_metadata.zip"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path("data/external/roboflow")
    exports = {"lesi": root / "Lesi_Intraoral.v2i.yolov8.zip",
               "focused_calculus": root / "Calculus_Dataset.v1i.yolov8.zip",
               "focused_discoloration": root / "Tooth_Discoloration_Dataset.v1i.yolov8.zip"}
    report = summarize(args.view, args.registry, args.metadata, exports)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
