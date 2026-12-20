"""Compare projected source annotations on shared validation photo families."""

import argparse
import hashlib
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from PIL import ImageDraw

from aidl_ml.detection import CLASSES
from aidl_ml.detection.diagnostics import font, match_boxes
from aidl_ml.detection.geometry import area, card, distribution, loose_pairs, sheets
from aidl_ml.detection.review import iou


def compare(registry, validation_ids):
    groups = defaultdict(lambda: {"families": set(), "a_boxes": 0, "b_boxes": 0,
                                  "iou50": 0, "center_extra": 0, "mutual_extra": 0,
                                  "best_iou_a": [], "matched_area_b_over_a": []})
    examples = defaultdict(list)
    families = set()
    with registry.open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            ident = row["image_id"]
            if ident not in validation_ids:
                continue
            # Use one image per source and class within a family.
            source_boxes = {}
            for evidence in sorted(row["evidence"], key=lambda e: e["name"]):
                source = evidence["source"]
                if source == "school":
                    continue
                by_class = defaultdict(list)
                for box in evidence["projected"]:
                    if box["target"] in CLASSES and box["kind"] != "pseudo":
                        by_class[box["target"]].append(box)
                for cls, boxes in by_class.items():
                    source_boxes.setdefault((source, cls), boxes)
            for cls in CLASSES:
                sources = sorted(s for s, c in source_boxes if c == cls)
                for a, b in combinations(sources, 2):
                    families.add(ident)
                    aa, bb = source_boxes[a, cls], source_boxes[b, cls]
                    key = a, b, cls
                    group = groups[key]
                    group["families"].add(ident)
                    group["a_boxes"] += len(aa)
                    group["b_boxes"] += len(bb)
                    matches, up, ua = match_boxes(aa, bb)
                    loose = loose_pairs(aa, bb, up, ua)
                    group["iou50"] += len(matches)
                    group["center_extra"] += len(loose)
                    group["mutual_extra"] += sum(p["prediction_center_in_reference"] and
                        p["reference_center_in_prediction"] for p in loose)
                    for ref in aa:
                        group["best_iou_a"].append(max(iou(ref["box"], p["box"]) for p in bb))
                    for ai, bi in ([(ai, bi) for ai, bi, _ in matches] +
                                   [(p["annotation"], p["prediction"]) for p in loose]):
                        group["matched_area_b_over_a"].append(area(bb[bi]["box"]) / area(aa[ai]["box"]))
                    # Select an A box deterministically, then its closest B box.
                    ai = int.from_bytes(hashlib.sha256(f"42:{ident}:{key}".encode()).digest()[:4], "big") % len(aa)
                    bi = max(range(len(bb)), key=lambda i: iou(aa[ai]["box"], bb[i]["box"]))
                    examples[key].append({"id": ident, "a_box": aa[ai]["box"], "b_box": bb[bi]["box"],
                                          "iou": iou(aa[ai]["box"], bb[bi]["box"])})
    result = {}
    for (a, b, cls), group in sorted(groups.items()):
        key = f"{a} / {b} / {cls}"
        result[key] = {**{k: v for k, v in group.items()
                          if k not in {"families", "best_iou_a", "matched_area_b_over_a"}},
                       "families": len(group["families"]),
                       "best_iou_a": distribution(group["best_iou_a"]),
                       "matched_area_b_over_a": distribution(group["matched_area_b_over_a"])}
    return result, examples, len(families)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/detection/v3_source"))
    parser.add_argument("--registry", type=Path, default=Path("data/curated/dental_registry_v1/manifest.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = json.loads((args.data / "provenance.json").read_text(encoding="utf8"))
    ids = {i for i, r in provenance.items() if r["split"] == "valid"}
    args.output.mkdir(parents=True, exist_ok=False)
    groups, examples, families = compare(args.registry, ids)
    cards, selected = [], []
    paths = {p.stem: p for p in (args.data / "images/valid").iterdir()}
    for (a, b, cls), items in sorted(examples.items()):
        item = min(items, key=lambda v: hashlib.sha256(f'42:{v["id"]}'.encode()).digest())
        display = {"source": a, "class": cls, "label": ""}
        image = card(paths[item["id"]], display, item["a_box"], item["b_box"])
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 317, 490, 385), fill="#182332")
        draw.text((12, 320), f"{cls} | green: {a}", fill="white", font=font(18))
        draw.text((12, 347), f'orange: {b} | IoU {item["iou"]:.2f}', fill="white", font=font(15))
        cards.append(image)
        selected.append({"source_a": a, "source_b": b, "class": cls, **item})
    sheets(cards, args.output / "examples", "Shared photo family | green: source A | orange: source B")
    report = {"split": "val", "families_with_shared_class": families, "groups": groups,
              "examples": selected, "limitations": [
                  "Source pairs and classes can share families and are not independent.",
                  "Sources may republish the same annotations.",
                  "Boxes are projected to the canonical image using registry transforms.",
                  "One source image per source and class is selected by name within a family."]}
    (args.output / "cross_source.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
