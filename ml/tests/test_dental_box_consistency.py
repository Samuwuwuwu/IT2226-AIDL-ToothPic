from copy import deepcopy

import pytest

from aidl_ml.detection.box_consistency import (
    BoxCollector,
    broad_covers_separate,
    compare_sources,
    original_evidence,
    quantiles,
    replay_refined,
    source_representatives,
)
from aidl_ml.detection.family_merge import merge_family_refined
from aidl_ml.detection.coarse_repair import repair_restored_coarse
from aidl_ml.detection.quality_view import deduplicate


def annotation(box):
    return {"target": "calculus", "box": box, "kind": "source_box", "original_label": "Calculus"}


def fixture_row():
    broad = [.05, .05, .75, .4]
    left, right = [.1, .1, .3, .3], [.45, .1, .65, .3]
    evidence = [
        {"source": "ods", "name": "broad", "projected": [annotation(broad)]},
        {"source": "lesi", "name": "fine", "projected": [annotation(left), annotation(right)]},
    ]
    anchors = [{"target": "calculus", "source": "ods", "source_image": "broad"}]
    boxes, _, unresolved = merge_family_refined(evidence, anchors)
    boxes, _ = deduplicate(boxes)
    row = {
        "status": "accepted", "split": "train", "image_id": "example",
        "metrics": {"width": 800, "height": 600}, "primary_source": "ods",
        "originality": "unverified",
        "members": [{"node": "n", "name": "broad"}], "decisions": [{"node": "n"}],
        "annotations": boxes, "unresolved": [{"reason": "unmatched_variant", "annotation": a} for a in unresolved],
    }
    return row, broad, left, right


def test_quantiles_use_linear_interpolation():
    q = quantiles([0, 10])
    assert q["p10"] == 1
    assert q["p50"] == 5
    assert q["p90"] == 9
    assert quantiles([]) == {}


def test_refined_replay_and_source_evidence_do_not_duplicate_linked_broad_boxes():
    row, broad, left, right = fixture_row()
    groups = original_evidence(row)
    sources = source_representatives(row, groups)
    assert sources["calculus", "ods"] == [broad]
    assert sources["calculus", "lesi"] == [left, right]
    assert replay_refined(row, groups) == ({}, {})
    assert broad_covers_separate(broad, [left, right])
    assert not broad_covers_separate(broad, [left, left])
    assert compare_sources([broad], [left, right])["left_broad"] == 1


def test_collector_counts_photos_once_and_keeps_pseudo_out_of_source_evidence():
    row, *_ = fixture_row()
    row["annotations"].append({
        "target": "plaque", "box": [.1, .1, .2, .2], "kind": "pseudo", "source": "school_pseudo",
    })
    collector = BoxCollector()
    collector.add(row)
    rows = {(r["view"], r["split"], r["class"], r["source"]): r for r in collector.box_rows()}
    exported = rows["export", "train", "calculus", "ALL"]
    assert exported["images"] == 1
    assert exported["boxes"] == 2
    assert exported["boxes_per_image_p50"] == 2
    assert exported["area_p50"] == pytest.approx(.04)
    assert ("source_representative", "train", "plaque", "ALL") not in rows
    assert rows["photo_primary", "train", "plaque", "ods"]["boxes"] == 1
    photo = next(collector.preprocessing_rows(["calculus", "plaque"]))
    assert photo["photos"] == photo["calculus"] == photo["plaque"] == 1
    pair = next(r for r in collector.pair_rows() if r["split"] == "train")
    assert pair["shared_images"] == 1
    assert pair["right_broad_multi"] == 1


def test_excluded_records_do_not_enter_stats():
    collector = BoxCollector()
    collector.add({"status": "excluded"})
    assert not list(collector.box_rows())
    assert not collector.totals


def test_coarse_repair_uses_original_child_boxes_after_targets_expand():
    row, broad, _, _ = fixture_row()
    children = deepcopy(row["annotations"])
    for child in children:
        child["box"] = [0, 0, 1, 1]
        child["related_evidence"] = []
    original = {"target": "calculus", "box": broad, "kind": "source_box",
                "source": "ods", "source_image": "broad"}
    parent = {**original, "merged_from": [original], "related_evidence": []}
    inputs = [*children, parent]
    repaired, counts = repair_restored_coarse(inputs)
    assert counts == {"calculus": 1}
    assert len(repaired) == 2
    assert all(original in child["related_evidence"] for child in repaired)
    assert inputs[-1] == parent
    assert repair_restored_coarse(repaired)[1] == {}


def test_coarse_repair_keeps_a_target_without_two_surviving_children():
    row, broad, _, _ = fixture_row()
    original = {"target": "calculus", "box": broad, "kind": "source_box",
                "source": "ods", "source_image": "broad"}
    parent = {**original, "merged_from": [original], "related_evidence": []}
    repaired, counts = repair_restored_coarse([row["annotations"][0], parent])
    assert counts == {}
    assert len(repaired) == 2
