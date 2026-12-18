import sys
from pathlib import Path

import pytest
from aidl_ml.annotation.schemas import ImageRecord
from aidl_ml.dataset_screen import CANONICAL_CLASSES

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from run_toothvlm_school_pilot import sample_school, summarize
from screen_school_oral_regions import select_sample, validate_result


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
