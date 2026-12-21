"""Build a separate, photo-family-grouped view of selected source annotations.

The registry, original exports and existing splits are read only. A class is
copied only when its boxes can be placed on the selected image. Unresolved
classes and candidate disagreements are recorded in the evidence ledger.
"""

import argparse
import hashlib
import json
import os
import tempfile
import zipfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from aidl_ml.datasets.manifest import ImageStore
from audit_dental_pixel_quality import flags, measure
from audit_roboflow_candidates import ARCHIVES, CLASSES, ROOT, Union, overlap
from build_dental_registry import project_boxes, verified_transform
from build_dental_pooled_splits import assign_pooled

REGISTRY = Path("data/curated/dental_registry_v1/manifest.jsonl")
FAMILIES = Path("data/audits/dental_photo_families_v1/families.jsonl")
BASE = Path("data/splits/dental_family_agreement_v1")
MATCHES = Path("data/audits/roboflow_candidate_final_v3/matches.jsonl")
QUALITY = Path("data/audits/dental_pixel_quality_v1/metrics.jsonl")
OUTPUT = Path("data/splits/dental_family_candidate_v2")

# The previous visual audit supports selective use, not wholesale replacement.
ALLOWED = {
    "missing_tooth": {"hypodontia"},
    "teeth_calculus": {"calculus"},
    "oral_diseases": {"mouth_ulcer", "gingivitis", "tooth_discoloration", "caries"},
    "seer": {"tooth_discoloration", "gingivitis"},
    "oral_detector": {"mouth_ulcer", "plaque"},
}


def lines(path):
    with path.open(encoding="utf8") as stream:
        yield from map(json.loads, stream)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_lines(path, rows):
    with path.open("w", encoding="utf8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf8")


def geometry_conflict(left, right):
    """Flag strongly overlapping same-class boxes with very different extents."""
    for a in left:
        same = [overlap(a["box"], b["box"]) for b in right if a["target"] == b["target"]]
        if same and max(iou for iou, _ in same) < .25 and max(c for _, c in same) >= .65:
            return True
    return False


def project_one(boxes, transform):
    # One clipped box must not silently remove the other boxes in a source.
    result = project_boxes(boxes, np.asarray(transform, dtype=np.float64))
    return result if result is not None else None


def build(output, seed):
    if output.exists():
        raise FileExistsError(f"{output} already exists. Choose a new output directory.")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(seed)
    old = sorted(lines(REGISTRY), key=lambda r: r["image_id"])
    family_of = {member: g["family_id"] for g in lines(FAMILIES) for member in g["members"]}
    if set(family_of) != {r["image_id"] for r in old}:
        raise ValueError("Family map does not cover the registry")
    base_rows = [r for split in ("train", "valid", "test") for r in lines(BASE / f"{split}.jsonl")]
    base_groups = defaultdict(list)
    for row in base_rows:
        base_groups[family_of[row["image_id"]]].append(row)
    candidates = list(lines(MATCHES))
    if any(r["candidate_index"] != i for i, r in enumerate(candidates)):
        raise ValueError("Candidate indices are not contiguous")
    union = Union(len(candidates))
    for i, row in enumerate(candidates):
        for link in row["candidate_links"]:
            union.join(i, link["index"])
    groups = defaultdict(list)
    for i in range(len(candidates)):
        groups[union.root(i)].append(i)
    quality = {r["sha256"]: r for r in lines(QUALITY) if "metrics" in r}
    attached, fresh, bridges = defaultdict(list), [], []
    withheld = Counter()
    for indices in groups.values():
        selected = [i for i in indices if any(a["target"] in ALLOWED.get(candidates[i]["source"], set())
                                               for a in candidates[i]["boxes"])]
        if not selected:
            continue
        linked = {family_of[old[candidates[i]["registry"]["index"]]["image_id"]]
                  for i in indices if candidates[i]["registry"] is not None}
        active = linked & base_groups.keys()
        if len(linked) > 1:
            # A candidate linking several existing families cannot safely supply
            # boxes. Keep the existing records, and keep them in one split.
            bridges.append(sorted(active))
            withheld["ambiguous_links"] += 1
        elif linked and not active:
            withheld["linked_to_previously_excluded_or_inactive"] += 1
        elif active:
            attached[next(iter(active))].extend(selected)
        else:
            fresh.append(selected)

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=output.name + ".building-", dir=output.parent) as temp:
        stage = Path(temp)
        with ExitStack() as stack:
            stores = {}
            archives = {s: stack.enter_context(zipfile.ZipFile(ROOT / "archives" / name))
                        for s, name in ARCHIVES.items() if s in ALLOWED}

            @lru_cache(maxsize=96)
            def read(ref_path, member):
                if ref_path not in stores:
                    stores[ref_path] = stack.enter_context(ImageStore(Path(ref_path)))
                with stores[ref_path].open(member) as stream:
                    return stream.read()

            def raw_ref(ref):
                return read(ref["path"], ref["member"])

            @lru_cache(maxsize=96)
            def candidate_raw(i):
                r = candidates[i]
                raw = archives[r["source"]].read(r["member"])
                if hashlib.sha256(raw).hexdigest() != r["sha256"]:
                    raise ValueError("Candidate image hash differs from audit")
                return raw

            def fit(raw, reference):
                if raw == reference:
                    return np.eye(3)
                for orientation in (None, Image.Transpose.FLIP_LEFT_RIGHT):
                    fitted = verified_transform(raw, reference, orientation)
                    if fitted:
                        return fitted[0]
                return None

            def candidate_boxes(i):
                row = candidates[i]
                return [{"target": a["target"], "original_label": a["label"], "box": a["box"],
                         "kind": a["kind"], "source": row["source"], "source_image": row["member"],
                         "annotation_ref": row["member"]}
                        for a in row["boxes"] if a["target"] in ALLOWED[row["source"]]]

            evidence, result, excluded = [], [], []
            work = [(fid, rows, attached[fid]) for fid, rows in sorted(base_groups.items())]
            work += [("candidate_" + min(candidates[i]["sha256"] for i in group), [], group)
                     for group in fresh]
            for count, (fid, base, incoming) in enumerate(work, 1):
                if base:
                    # Prefer the image already carrying the most distinct source findings.
                    rep = min(base, key=lambda r: (-len({a["target"] for a in r["annotations"]}),
                              len(quality.get(r["sha256"], {}).get("flags", [])), r["sha256"]))
                    ref, image_hash = rep["image_ref"], rep["sha256"]
                    reference = raw_ref(ref)
                    chosen = {c: [a for a in rep["annotations"] if a["target"] == c]
                              for c in {a["target"] for a in rep["annotations"]} & set(CLASSES)}
                    chosen_sources = {c: "existing" for c in chosen}
                else:
                    j = min(incoming, key=lambda i: (-len({a["target"] for a in candidate_boxes(i)}),
                                                     candidates[i]["source"], candidates[i]["sha256"]))
                    rep = candidates[j]
                    ref = {"type": "zip", "path": (ROOT / "archives" / ARCHIVES[rep["source"]]).as_posix(),
                           "member": rep["member"]}
                    image_hash, reference = rep["sha256"], candidate_raw(j)
                    boxes = candidate_boxes(j)
                    chosen = {c: [a for a in boxes if a["target"] == c] for c in {a["target"] for a in boxes}}
                    chosen_sources = {c: rep["source"] for c in chosen}
                if hashlib.sha256(reference).hexdigest() != image_hash:
                    raise ValueError("Representative image hash differs from manifest")
                unresolved, conflict = [], False
                # Retain a single source's boxes per class. Distinct findings can be added.
                sources = [("base", r["sha256"], r["image_ref"], r["annotations"], None) for r in base
                           if r["sha256"] != image_hash]
                sources += [(candidates[i]["source"], candidates[i]["sha256"], None, candidate_boxes(i), i)
                            for i in incoming]
                for source, digest, other_ref, boxes, i in sources:
                    boxes = [a for a in boxes if a["target"] in CLASSES]
                    if not boxes:
                        continue
                    targets = {a["target"] for a in boxes}
                    # Already chosen classes need comparison only when a verified transform is available.
                    transform = np.eye(3) if digest == image_hash else None
                    if i is not None and transform is None and base:
                        link = candidates[i]["registry"]
                        if link and link["transform"] is not None and old[link["index"]]["sha256"] == image_hash:
                            transform = np.asarray(link["transform"])
                    if transform is None and targets - chosen.keys():
                        transform = fit(candidate_raw(i) if i is not None else raw_ref(other_ref), reference)
                    projected = project_one(boxes, transform) if transform is not None else None
                    evidence.append({"family_id": fid, "source": source, "sha256": digest,
                                     "candidate_index": i, "projected": projected is not None,
                                     "targets": sorted(targets)})
                    if projected is None:
                        if i is None:
                            unresolved.extend(sorted(targets - chosen.keys()))
                        else:
                            withheld["candidate_alignment_unresolved"] += 1
                        continue
                    for c in sorted(targets):
                        cb = [a for a in projected if a["target"] == c]
                        if c in chosen:
                            if source != "base" and geometry_conflict(cb, chosen[c]):
                                conflict = True
                        else:
                            chosen[c], chosen_sources[c] = cb, source
                if conflict or any(c not in chosen for c in unresolved):
                    reason = "extent_disagreement" if conflict else "unresolved_class_alignment"
                    excluded.append({"family_id": fid, "reason": reason, "targets": sorted(set(unresolved))})
                    continue
                boxes = [a for c in CLASSES for a in chosen.get(c, [])]
                if not boxes:
                    continue
                q = quality.get(image_hash)
                metrics = q["metrics"] if q else measure(reference)
                result.append({"image_id": "img_" + image_hash, "family_id": fid, "sha256": image_hash,
                               "image_ref": ref, "primary_source": (rep.get("primary_source") if base else rep["source"]),
                               "supervision": "source_positive_only", "annotations": boxes,
                               "class_sources": chosen_sources, "coverage_assumed": sorted(chosen),
                               "metrics": metrics, "flags": flags(metrics)})
                if count % 1000 == 0:
                    print(f"Merged {count}/{len(work)} families", flush=True)

        if len({r["image_id"] for r in result}) != len(result):
            raise ValueError("A representative occurs in more than one family")
        # A candidate may connect two previously separate families. Preserve
        # both records but assign their connected component to a single split.
        family_ids = sorted({r["family_id"] for r in result})
        index = {fid: i for i, fid in enumerate(family_ids)}
        components = Union(len(family_ids))
        for linked in bridges:
            retained = [index[fid] for fid in linked if fid in index]
            for j in retained[1:]:
                components.join(retained[0], j)
        groups_for_split = defaultdict(list)
        for row in result:
            groups_for_split[components.root(index[row["family_id"]])].append(row)
        units = []
        for members in groups_for_split.values():
            group_id = min(r["family_id"] for r in members)
            units.append({"image_id": group_id, "primary_source": min(r["primary_source"] for r in members),
                          "annotations": [a for r in members for a in r["annotations"]]})
        assign_pooled(units, seed)
        assigned = []
        for unit, members in zip(units, groups_for_split.values(), strict=True):
            for row in members:
                assigned.append({**row, "split": unit["split"], "split_reason": unit["split_reason"],
                                 "split_group_id": unit["image_id"]})
        for split in ("train", "valid", "test"):
            write_lines(stage / f"{split}.jsonl", (r for r in assigned if r["split"] == split))
        write_lines(stage / "evidence.jsonl", evidence)
        write_lines(stage / "excluded.jsonl", excluded)
        write_lines(stage / "quality.jsonl", ({k: r[k] for k in ("image_id", "family_id", "sha256", "image_ref",
                    "primary_source", "metrics", "flags", "split")} |
                    {"labels": sorted({a["target"] for a in r["annotations"]})} for r in assigned))
        counts = Counter(c for r in assigned for c in {a["target"] for a in r["annotations"]})
        summary = {"policy": "experimental_source_family_merge_v2", "seed": seed,
                   "selected_classes_by_source": {s: sorted(c) for s, c in ALLOWED.items()},
                   "families": len(assigned), "class_family_counts": dict(counts),
                   "split_counts": dict(Counter(r["split"] for r in assigned)),
                   "excluded_families": dict(Counter(r["reason"] for r in excluded)),
                   "candidate_groups_withheld": dict(withheld),
                   "split_groups": len(units),
                   "notes": "One representative per detected photo family. One source per class. "
                            "Ambiguously linked families share a split; their candidate boxes are withheld. "
                            "Unknown labels stay unknown. Photo grouping does not establish patient independence."}
        write_json(stage / "summary.json", summary)
        write_json(stage / "run.json", {"seed": seed, "script_sha256": sha(Path(__file__)),
                   "inputs": {str(p): sha(p) for p in (REGISTRY, FAMILIES, MATCHES, QUALITY,
                               *(BASE / f"{s}.jsonl" for s in ("train", "valid", "test")),
                               *(ROOT / "archives" / ARCHIVES[s] for s in ALLOWED))},
                   "outputs": {p.name: sha(p) for p in sorted(stage.iterdir()) if p.is_file()}})
        # TemporaryDirectory cleans only its own empty staging folder after the rename.
        os.replace(stage, output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(build(args.output, args.seed), indent=2))


if __name__ == "__main__":
    main()
