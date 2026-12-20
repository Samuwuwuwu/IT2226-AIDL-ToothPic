from collections import Counter

import pytest

from aidl_ml.detection.localization_audit import added_counts, choose, compare, reference_counts, summarize


def box(target, coords, score=0.1):
    return {"target": target, "box": coords, "score": score}



def test_strict_center_and_unknown_are_separate():
    refs = [box("caries", [.4, .4, .6, .6]), box("plaque", [.1, .1, .2, .2])]
    preds = [box("caries", [.2, .2, .8, .8]), box("plaque", [.1, .1, .2, .2]),
             box("calculus", [.7, .7, .9, .9])]
    counts, strict, loose, unmatched_p, unmatched_a = compare(refs, preds, {"caries", "plaque"})
    assert len(strict) == 1 and len(loose) == 1
    assert unmatched_p == {2} and not unmatched_a
    assert counts["caries"]["oversized_center_extra"] == 1
    assert counts["calculus"]["unmatched_out_of_scope"] == 1
    assert summarize(counts["caries"])["center_recall"] == 1
    assert summarize(counts["calculus"])["scoped_strict_precision"] is None
    added = added_counts(refs, preds, {"caries", "plaque"}, strict, loose)
    assert added["caries"]["center_only"] == 1
    assert added["plaque"]["strict_match"] == 1
    assert added["calculus"]["unknown"] == 1


def test_added_boxes_distinguish_duplicates_and_missing_references():
    refs = [box("caries", [.2, .2, .4, .4])]
    preds = [box("caries", [.2, .2, .4, .4], .5), box("caries", [.21, .21, .39, .39]),
             box("caries", [.7, .7, .8, .8]), box("plaque", [.7, .7, .8, .8])]
    _, strict, loose, _, _ = compare(refs, preds, {"caries", "plaque"})
    added = added_counts(refs, preds, {"caries", "plaque"}, strict, loose)
    assert added["caries"]["added_boxes"] == 2
    assert added["caries"]["unmatched_with_class_reference"] == 2
    assert added["caries"]["duplicate_iou50"] == 1
    assert added["plaque"]["no_reference_in_assumed_scope"] == 1
    assert summarize(Counter(predictions=2, references=4, strict_matches=1))["strict_recall"] == pytest.approx(.25)


def test_sampling_is_deterministic_and_prefers_low_score_and_distinct_images():
    items = [{"id": ident, "class": "caries", "cohort": "unmatched", "index": i,
              "source": source, "score": score}
             for i, (ident, source, score) in enumerate([
                 ("a", "s1", .8), ("a", "s1", .1), ("b", "s2", .1), ("c", "s1", .1)])]
    selected = choose(items, 3)
    assert selected == choose(list(reversed(items)), 3)
    assert len({item["id"] for item in selected}) == 3
    assert all(item["score"] < .25 for item in selected)


def test_reference_recall_is_attributed_to_the_recorded_source():
    refs = [{**box("caries", [.1, .1, .2, .2]), "source": "a"},
            {**box("caries", [.6, .6, .8, .8]), "source": "b"}]
    preds = [box("caries", [.1, .1, .2, .2]), box("caries", [.5, .5, .9, .9])]
    _, strict, loose, _, _ = compare(refs, preds, {"caries"})
    counts = reference_counts(refs, strict, loose)
    assert counts["a", "caries"] == Counter(references=1, strict_matches=1)
    assert counts["b", "caries"] == Counter(references=1, center_extra=1)
