"""Independently check the proposed splits with the existing ORB audit."""

from functools import lru_cache

import cv2
import numpy as np

from aidl_ml.detection.dataset_families import Components, group_id
from aidl_ml.detection.dataset_pipeline import assign_splits
from audit_dental_split_leakage import build_tables, describe, verify, votes_for
from audit_roboflow_candidates import gray


def audit_and_regroup(records, inputs, allocate, seed, progress=print):
    rows = [r for r in records if r["status"] == "accepted"
            or r.get("reason") == "unverified_original_in_holdout"]
    if not rows:
        return []
    node_for_hash = {n["sha256"]: i for i, n in sorted(inputs.nodes.items())}

    @lru_cache(maxsize=128)
    def image(i):
        return gray(inputs.raw(node_for_hash[rows[i]["sha256"]]))

    points, descriptors, offsets = [], [], [0]
    for i in range(len(rows)):
        p, d = describe(image(i))
        points.append(p)
        descriptors.append(d)
        offsets.append(offsets[-1] + len(d))
        if (i + 1) % 1000 == 0:
            progress(f"Indexed {i + 1}/{len(rows)} images for leakage check")
    points, descriptors = np.concatenate(points), np.concatenate(descriptors)
    offsets = np.asarray(offsets)
    bits, tables = build_tables({"descriptors": descriptors, "offsets": offsets})
    links = []
    while True:
        cv2.setRNGSeed(42)
        splits = [r.get("split") if r["status"] == "accepted" else None for r in rows]
        found = []
        for i, split in enumerate(splits):
            if split not in {"valid", "test"}:
                continue
            original = image(i)
            flipped = cv2.flip(original, 1)
            queries = [(points[offsets[i]:offsets[i + 1]], descriptors[offsets[i]:offsets[i + 1]], original),
                       (*describe(flipped), flipped)]
            allowed = np.array([s == "train" or (s == "valid" and split == "test") for s in splits])
            ranked = []
            for orientation, (_, d, _) in enumerate(queries):
                votes = votes_for(d, bits, tables, len(rows))
                votes[~allowed] = 0
                k = min(15, int((votes > 0).sum()))
                if k:
                    ranked.extend((float(votes[j]), int(j), orientation)
                                  for j in np.argpartition(votes, -k)[-k:])
            checked = set()
            for _, j, orientation in sorted(ranked, reverse=True):
                if j in checked:
                    continue
                checked.add(j)
                p, d, im = queries[orientation]
                a, b = offsets[j:j + 2]
                proof = verify(p, d, im, points[a:b], descriptors[a:b], image(j).shape, lambda: image(j))
                if proof:
                    found.append({"query": rows[i]["image_id"], "reference": rows[j]["image_id"], **proof})
        if not found:
            break
        links.extend(found)
        by_image = {r["image_id"]: r["split_group_id"] for r in rows}
        components = Components(set(by_image.values()))
        for link in found:
            components.join(by_image[link["query"]], by_image[link["reference"]])
        merged = {}
        for group in components.groups():
            if len(group) > 1:
                new_id = group_id("split_", group)
                merged.update({old: new_id for old in group})
        if not merged:
            raise ValueError("Leakage links did not merge distinct split groups")
        for row in records:
            row["split_group_id"] = merged.get(row["split_group_id"], row["split_group_id"])
            if row.get("reason") == "unverified_original_in_holdout":
                row["status"] = "accepted"
                del row["reason"]
        assign_splits(records, allocate, seed)
        progress(f"Grouped {len(found)} additional cross-split photo matches; checking again")
    return links
