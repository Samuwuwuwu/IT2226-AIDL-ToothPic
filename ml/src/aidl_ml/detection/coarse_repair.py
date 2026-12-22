"""Repair restored coarse targets when their distinct source targets survived."""

from collections import Counter, defaultdict
from copy import deepcopy
from itertools import combinations

from aidl_ml.detection.data import yolo_line
from aidl_ml.detection.family_merge import box_area, fraction_inside, same_region


def evidence_key(a):
    return (a.get("target"), a.get("source"), a.get("source_image"),
            a.get("source_box_index"), tuple(a.get("box", ())))


def repair_restored_coarse(annotations):
    """Reuse the refined merge's coarse rule on surviving source evidence.

    Only an unchanged, single-source target can be removed. Two distinct
    surviving targets must contain original children from the same other
    source image. The restored target and its links remain as evidence.
    """
    result = deepcopy(annotations)
    proposals = {}
    for i, parent in enumerate(result):
        originals = parent.get("merged_from", [])
        if (parent.get("kind") == "pseudo" or len(originals) != 1
                or parent.get("deduplicated_targets")
                or yolo_line(parent["target"], parent["box"])
                != yolo_line(originals[0]["target"], originals[0]["box"])):
            continue
        original = originals[0]
        children = defaultdict(list)
        for j, target in enumerate(result):
            if i == j or target["target"] != parent["target"] or target.get("kind") == "pseudo":
                continue
            for child in target.get("merged_from", []):
                if (child["source"] == original["source"] or child.get("kind") == "pseudo"
                        or box_area(child["box"]) > .65 * box_area(original["box"])
                        or fraction_inside(child["box"], original["box"]) < .85):
                    continue
                children[child["source"], child.get("source_image")].append((j, child["box"]))
        pairs = []
        for candidates in children.values():
            for (j, a), (k, b) in combinations(candidates, 2):
                if j != k and not same_region(a, b, .15, .25):
                    pairs.append((j, k))
        if pairs:
            proposals[i] = pairs

    removed, protected, counts = set(), set(), Counter()
    for i in sorted(proposals, key=lambda n: (box_area(result[n]["box"]), n)):
        if i in protected:
            continue
        surviving = [(j, k) for j, k in proposals[i] if j not in removed and k not in removed]
        if not surviving:
            continue
        linked = {j for pair in surviving for j in pair}
        parent = result[i]
        evidence = [*parent["merged_from"], *parent.get("related_evidence", [])]
        for j in sorted(linked):
            related = result[j].setdefault("related_evidence", [])
            seen = {evidence_key(a) for a in related}
            for a in evidence:
                key = evidence_key(a)
                if key not in seen:
                    related.append(deepcopy(a))
                    seen.add(key)
        removed.add(i)
        protected.update(linked)
        counts[parent["target"]] += 1
    return [a for i, a in enumerate(result) if i not in removed], counts
