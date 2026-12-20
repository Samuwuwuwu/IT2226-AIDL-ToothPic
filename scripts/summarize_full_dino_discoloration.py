"""Export aggregate label-guided discoloration comparison statistics."""

import argparse
import json
import statistics
from pathlib import Path

from compare_school_dino import nms
from summarize_school_dino_geometry import contains_center


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--full", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    manifest = json.loads((args.run / "manifest.json").read_text(encoding="utf-8"))
    def load(path):
        with path.open(encoding="utf-8") as f:
            return {r["image_id"]: r["result"] for r in map(json.loads, f)}
    dino = load(args.run / "dino.jsonl")
    tooth = load(args.full / "toothvlm.jsonl")
    results = {}
    for floor in (0.2, 0.3, 0.4):
        da, ta = [], []
        covered = 0
        for r in manifest:
            ds = nms([b for b in dino[r["image_id"]] if b["score"] >= floor])
            ts = nms([b for b in tooth[r["image_id"]] if b["canonical_class"] == "tooth_discoloration"
                      and b["score"] >= 0.4])
            def area(b):
                x1, y1, x2, y2 = b["box"]
                return (x2-x1)*(y2-y1)/(r["width"]*r["height"])
            da.extend(map(area, ds))
            ta.extend(map(area, ts))
            covered += sum(any(contains_center(b["box"], a["box"]) for b in ds) for a in ts)
        results[f"{floor:.2f}"] = {
            "dino_median_area_fraction": statistics.median(da) if da else None,
            "tooth_median_area_fraction": statistics.median(ta) if ta else None,
            "tooth_centers_covered": covered, "tooth_boxes": len(ta)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"images": len(manifest), "thresholds": results,
        "note": "Teacher-center coverage is not clinical recall and favors broad boxes."},
        indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
