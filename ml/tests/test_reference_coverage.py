import pytest

from aidl_ml.annotation.coverage import (
    coverage_metrics,
    maximum_matches,
    prepare_coverage,
    reference_overlap,
)


def test_large_box_can_cover_a_small_reference():
    reference = (10, 10, 20, 20)
    prediction = (0, 0, 40, 40)
    for mode in ("center", "iog25", "iog50", "iog75"):
        assert reference_overlap(prediction, reference, mode)
    assert not reference_overlap((0, 0, 14, 40), reference, "center")
    assert reference_overlap((0, 0, 14, 40), reference, "iog25")
    assert not reference_overlap((0, 0, 14, 40), reference, "iog50")
    with pytest.raises(ValueError):
        reference_overlap(prediction, reference, "unknown")


def test_one_to_one_matching_can_reassign_an_earlier_box():
    assert maximum_matches([0b11, 0b01]) == 2
    assert maximum_matches([0b01, 0b01, 0]) == 1


def test_coverage_counts_sites_and_reports_mixed_and_unmatched_boxes():
    positives = [{"box": (1, 1, 3, 3), "grade": "D2"}, {"box": (5, 1, 7, 3), "grade": "D5"}]
    negatives = [{"box": (9, 1, 11, 3), "grade": "D0"}]
    predictions = [{"box": (0, 0, 12, 4), "score": 0.8}, {"box": (0, 5, 2, 7), "score": 0.7},
                   {"box": (0, 0, 4, 4), "score": 0.1}]
    row = prepare_coverage(predictions, positives, negatives, "center")
    row["size"] = (20, 20)
    result = coverage_metrics({1}, {1: row}, 0.5)
    assert result["covered_positive"] == 2
    assert result["coverage_recall"] == 1
    assert result["hit_precision"] == 0.5
    assert result["mixed_predictions"] == 1
    assert result["unmatched_to_any_reference"] == 1
    assert result["negative_specificity"] == 0
    assert result["one_to_one"]["tp"] == 1
    assert result["image_presence"]["tp"] == 1


def test_empty_predictions_and_no_negative_references():
    row = prepare_coverage([], [{"box": (0, 0, 1, 1), "grade": "D1"}], [], "center")
    row["size"] = (10, 10)
    result = coverage_metrics({1}, {1: row}, 0.5)
    assert result["coverage_recall"] == 0
    assert result["hit_precision"] == 0
    assert result["negative_specificity"] is None
    assert result["image_presence"]["fn"] == 1
