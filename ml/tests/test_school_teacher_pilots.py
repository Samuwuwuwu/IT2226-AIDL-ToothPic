import sys
from pathlib import Path

import pytest
from aidl_ml.annotation.schemas import ImageRecord
from aidl_ml.dataset_screen import CANONICAL_CLASSES

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from experiment_toothvlm_anatomy import (
    covered_fraction,
    crop_predictions,
    local_predictions,
)
from experiment_toothvlm_hibogi_anatomy import center_metrics
from experiment_toothvlm_school import postprocess, predict_variant
from experiment_toothvlm_targeted import compare_boxes, folder_candidates, select_target
from run_toothvlm_school_pilot import sample_school, summarize
from screen_school_oral_regions import MEDIA_SCHEMA, select_sample, validate_result


def test_school_sample_is_balanced_and_repeatable():
    records = [ImageRecord(f"img_{label}_{i}", f"{label}/{i}.jpg", "school", None, label, 10, 10)
               for label in CANONICAL_CLASSES for i in range(5)]
    first = sample_school(records, 3, 42)
    assert first == sample_school(list(reversed(records)), 3, 42)
    assert [r.original_label for r in first] == list(CANONICAL_CLASSES) * 3
    with pytest.raises(ValueError):
        sample_school(records[:-5], 3, 42)


def test_summary_counts_images_and_boxes_separately():
    sample = [{"image_id": "one", "original_label": "caries"}]
    results = {"one": {"predictions": [{"canonical_class": "caries", "score": 0.8},
                                      {"canonical_class": "caries", "score": 0.6},
                                      {"canonical_class": "calculus", "score": 0.2}]}}
    group = summarize(sample, results, 0.4)["caries"]
    assert group["images_with_any_box"] == 1
    assert group["boxes_by_class"] == {"caries": 2}
    assert group["images_by_predicted_class"] == {"caries": 1}


def test_qwen_screen_accepts_tongue_and_rejects_invalid_fields():
    result = {"status": "usable", "visible_anatomy": ["tongue"], "issues": [], "reason": "Tongue visible."}
    assert validate_result(result) == result
    with pytest.raises(ValueError):
        validate_result({**result, "status": "healthy"})
    with pytest.raises(ValueError):
        validate_result({**result, "visible_anatomy": ["face"]})


def test_targeted_screen_keeps_sample_order():
    sample = [{"number": 3}, {"number": 1}, {"number": 2}]
    assert select_sample(sample, [2, 3]) == [{"number": 3}, {"number": 2}]
    with pytest.raises(ValueError):
        select_sample(sample, [1, 1])
    with pytest.raises(ValueError):
        select_sample(sample, [4])


def test_media_screen_validates_its_own_issue_vocabulary():
    result = {"status": "limited", "visible_anatomy": ["tongue"],
              "issues": ["stretch", "watermark"], "reason": "Visible overlay."}
    assert validate_result(result, MEDIA_SCHEMA) == result
    with pytest.raises(ValueError):
        validate_result(result)
    with pytest.raises(ValueError):
        validate_result({**result, "issues": ["unknown"]}, MEDIA_SCHEMA)


def test_variant_maps_crops_and_suppresses_only_same_class():
    from PIL import Image

    def predictor(_image):
        return [{"box": (1, 1, 10, 10), "score": 0.8, "canonical_class": "caries"}]

    with Image.new("RGB", (100, 50)) as image:
        predictions = predict_variant(predictor, image, halves=True)
    assert [p["box"] for p in predictions] == [(1, 1, 10, 10), (41, 1, 50, 10)]
    p = predictions[0]
    assert len(postprocess([p, {**p, "score": 0.7}, {**p, "canonical_class": "calculus"}])) == 2


def test_target_selection_uses_requested_score_before_global_ranking():
    import torch

    decoded = torch.tensor([[
        [1., 10., 20.], [2., 11., 21.], [5., 15., 25.], [6., 16., 26.],
        [0.95, 0.80, 0.10], [0.1, 0.2, 0.3], [0.1, 0.2, 0.3], [0.2, 0.70, 0.6],
    ]])
    selected = select_target(decoded, 3, 2)
    assert selected[:, 0].tolist() == [10., 20.]
    assert selected[:, 4].tolist() == pytest.approx([0.7, 0.6])
    assert selected[:, 5].tolist() == [3., 3.]
    with pytest.raises(ValueError):
        select_target(decoded, 4, 2)


def test_folder_candidates_preserve_source_class_and_exclude_ulcers():
    proposals = [
        {"box": (0, 0, 20, 20), "score": 0.9, "canonical_class": "calculus"},
        {"box": (0, 0, 20, 20), "score": 0.8, "canonical_class": "caries"},
        {"box": (30, 30, 40, 40), "score": 0.95, "canonical_class": "mouth_ulcer"},
    ]
    candidates = folder_candidates(proposals, 0.4)
    assert len(candidates) == 1
    assert candidates[0]["source_class"] == "calculus"
    assert candidates[0]["canonical_class"] == "tooth_discoloration"
    assert compare_boxes(candidates, candidates) == (1, 0, 0)


def test_anatomy_crop_predictions_map_to_source_and_empty_regions_skip():
    from PIL import Image

    def predictor(crop):
        assert crop.size == (40, 30)
        return [{"box": (2, 3, 20, 25), "score": 0.8, "canonical_class": "caries"}]

    with Image.new("RGB", (100, 80)) as image:
        assert crop_predictions(predictor, image, []) == []
        result = crop_predictions(predictor, image, [{"bounds": [10, 20, 50, 50]}])
    assert result[0]["box"] == (12, 23, 30, 45)
    assert covered_fraction(result[0]["box"], (10, 20, 50, 50)) == 1
    assert covered_fraction((0, 0, 10, 10), (5, 0, 15, 10)) == 0.5


def test_center_matching_uses_distinct_predictions_and_references():
    refs = {1: [{"box": (0, 0, 4, 4)}, {"box": (6, 0, 10, 4)}]}
    predictions = {1: [{"box": (0, 0, 10, 4)}, {"box": (0, 0, 4, 4)}]}
    result = center_metrics([1], predictions, refs, {1: {"width": 10, "height": 10}})
    assert result["matched"] == 2
    assert result["precision"] == result["recall"] == 1
    result = center_metrics([1], {1: predictions[1][:1]}, refs, {1: {"width": 10, "height": 10}})
    assert result["recall"] == 0.5
    assert result["any_box_center_coverage"] == 1


def test_zoom_review_clips_predictions_to_crop():
    predictions = [{"box": (5, 22, 30, 55), "canonical_class": "caries", "score": 0.8},
                   {"box": (60, 60, 70, 70), "canonical_class": "caries", "score": 0.7}]
    result = local_predictions(predictions, (10, 20, 50, 50), "caries")
    assert len(result) == 1
    assert result[0]["box"] == (0, 2, 20, 30)
