import importlib
from pathlib import Path

import pytest


@pytest.fixture
def review(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts" / "dental"))
    return (importlib.import_module("review_canonical_predictions"),
            importlib.import_module("summarize_canonical_visual_review"))


def box(target, coords, source="example", score=0.8):
    return {"target": target, "box": coords, "source": source, "score": score}


def test_reference_outcomes_and_unknown_labels(review):
    gallery, metrics = review
    annotations = [box("caries", [0, 0, .2, .2]), box("calculus", [.4, .4, .6, .6]),
                   box("plaque", [.7, .7, .9, .9])]
    predictions = [box("caries", [0, 0, .2, .2]), box("calculus", [0, 0, .2, .2]),
                   box("gingivitis", [.4, .4, .6, .6])]
    refs, known, predicted, unknown = metrics.measure_image(annotations, predictions)
    assert [r["outcome"] for r in refs] == ["matched", "localization", "missed_class"]
    assert refs[1]["wrong_class"] == "gingivitis"
    assert refs[1]["best_iou"] == 0
    assert "plaque" in known and "plaque" not in predicted
    assert unknown == {"gingivitis": 1}
    events = gallery.candidates("photo", annotations, predictions, ["example"])
    assert {(e["class"], e["cohort"]) for e in events} >= {
        ("caries", "matched"), ("calculus", "localization"),
        ("calculus", "cross_class"), ("plaque", "missed_class"),
        ("gingivitis", "unlabelled_prediction")}


def test_random_focus_and_selection_are_stable(review):
    gallery, _ = review
    annotations = [box("caries", [0, 0, .2, .2])]
    predictions = [box("caries", [0, 0, .2, .2], score=.9),
                   box("plaque", [.5, .5, .8, .8], score=.3)]
    assert gallery.random_focus(annotations, predictions) == (0, 0, 1)
    assert gallery.random_focus(annotations, []) == (0, None, None)
    items = [{"id": str(i), "source": str(i % 2), "cohort": "matched", "class": "caries",
              "annotation": 0, "prediction": 0} for i in range(8)]
    assert gallery.select_group(items, 4, 42, set()) == gallery.select_group(items[::-1], 4, 42, set())


def test_broad_region_can_cover_several_references(review):
    _, metrics = review
    annotations = [box("caries", [0, 0, .2, .2]), box("caries", [.3, 0, .5, .2])]
    predictions = [box("caries", [0, 0, .5, .2])]
    counts = metrics.spatial_agreement(annotations, predictions)["caries"]
    assert counts["strict_matches"] == 0
    assert counts["center_extra"] == 1
    assert counts["same_class_center_covered"] == 2
    assert counts["predicted_positive_photos"] == counts["center_photos"] == 1
