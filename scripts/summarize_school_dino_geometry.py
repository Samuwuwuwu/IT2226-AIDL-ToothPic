"""Summarize box size and teacher-center coverage without ground truth."""

import argparse
import json
import statistics
from pathlib import Path

from compare_school_dino import DIRECT, nms


def contains_center(outer, inner):
    x = (inner[0] + inner[2]) / 2
    y = (inner[1] + inner[3]) / 2
    return outer[0] <= x <= outer[2] and outer[1] <= y <= outer[3]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--full", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    manifest = json.loads((args.run / "manifest.json").read_text(encoding="utf-8"))
    def rows(path):
        with path.open(encoding="utf-8") as f:
            return {r["image_id"]: r["result"] for r in map(json.loads, f)}
    dino = rows(args.run / "dino.jsonl")
    tooth = rows(args.full / "toothvlm.jsonl")
    if not all(r["image_id"] in dino and r["image_id"] in tooth for r in manifest):
        raise ValueError("Incomplete prediction streams")
    result = {}
    for c in DIRECT:
        for style in ("direct", "visual"):
            for floor in (0.20, 0.30, 0.40):
                areas, tooth_areas = [], []
                covered = total = 0
                by_label = {}
                for r in manifest:
                    key = r["image_id"]
                    ds = nms([b for b in dino[key][style][c] if b["score"] >= floor])
                    ts = nms([b for b in tooth[key] if b["canonical_class"] == c and b["score"] >= 0.4])
                    scale = r["width"] * r["height"]
                    def area(b):
                        x1, y1, x2, y2 = b["box"]
                        return (x2-x1)*(y2-y1)/scale
                    areas.extend(area(b) for b in ds)
                    tooth_areas.extend(area(b) for b in ts)
                    total += len(ts)
                    covered += sum(any(contains_center(d["box"], t["box"]) for d in ds) for t in ts)
                    g = by_label.setdefault(r["original_label"], {"images": 0, "dino_images": 0, "tooth_images": 0})
                    g["images"] += 1
                    g["dino_images"] += bool(ds)
                    g["tooth_images"] += bool(ts)
                result[f"{c}/{style}/{floor:.2f}"] = {
                    "dino_median_area_fraction": statistics.median(areas) if areas else None,
                    "tooth_median_area_fraction": statistics.median(tooth_areas) if tooth_areas else None,
                    "tooth_centers_covered_by_dino": covered, "tooth_boxes": total,
                    "by_source_label": by_label}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"results": result, "note":
        "Teacher agreement only. Center coverage permits multiple hits and favors large boxes."},
        indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
