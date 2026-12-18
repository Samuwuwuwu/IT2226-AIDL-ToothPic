from pathlib import Path

import pytest
from PIL import Image


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import run_dental_teachers_hibogi

    return run_dental_teachers_hibogi


def test_crop_predictions_are_clipped_translated_and_deduplicated(study):
    def predict(_image):
        return [{"box": (-2, -2, 10, 10), "score": 0.8, "canonical_class": "caries"}]

    with Image.new("RGB", (100, 100)) as image:
        predictions = study.predict_crops(predict, image, [(10, 20, 60, 70)] * 2)
    assert len(predictions) == 1
    assert predictions[0]["box"] == (10, 20, 20, 30)


def test_geometry_diagnostics_keeps_class_and_size_errors_separate(study):
    ref = {"box": (10, 10, 20, 20)}
    refs = {i: [ref] for i in range(1, 6)}
    rows = [
        {"image_id": 1, "predictions": [{"box": (10, 10, 20, 20), "score": 0.9, "canonical_class": "caries"}]},
        {"image_id": 2, "predictions": [{"box": (10, 10, 20, 20), "score": 0.9, "canonical_class": "calculus"}]},
        {"image_id": 3, "predictions": [{"box": (0, 0, 30, 30), "score": 0.9, "canonical_class": "caries"}]},
        {"image_id": 4, "predictions": [{"box": (15, 10, 25, 20), "score": 0.9, "canonical_class": "caries"}]},
        {"image_id": 5, "predictions": []},
    ]
    counts = study.geometry_diagnostics(set(refs), rows, refs, 0.5)["per_reference_overlap"]
    assert counts == {
        "caries_iou_at_least_50": 1,
        "other_class_iou_at_least_50": 1,
        "oversized_caries_covers_reference": 1,
        "caries_iou_10_to_50": 1,
        "no_caries_iou_at_least_10": 1,
    }
