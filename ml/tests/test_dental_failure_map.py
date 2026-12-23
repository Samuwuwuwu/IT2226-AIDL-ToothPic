import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("cv2")

from aidl_ml.detection import CLASSES
from aidl_ml.detection.failure_map import (
    evaluation,
    folds,
    healthy_evaluation,
    supervision,
)


def row(source, group, split, positive, sources=None):
    return {"source": source, "group": group, "split": split, "positive": positive,
            "ambiguous": [], "sources": sources or [source], "evidence": {c: [source] for c in positive}}


def test_source_holdout_removes_linked_families_and_ignores_test():
    rows = [row("a", "shared", "train", ["caries"], ["a", "b"]),
            row("b", "shared", "train", ["caries"]),
            row("b", "other", "train", ["caries"]),
            row("a", "test", "test", ["caries"])]
    split, _, _ = folds({"rows": rows, "canonical_count": len(rows)}, minimum=1)
    train, challenge = split["a"]
    assert train == [2]
    assert challenge == [0]


def test_source_holdout_removes_merged_evidence_on_other_rasters():
    rows = [row("a", "a:1", "train", ["caries"]),
            row("b", "b:1", "train", ["caries"]),
            row("b", "b:2", "train", ["caries"])]
    rows[1]["evidence"]["caries"].append("a")
    split, eligible, _ = folds({"rows": rows, "canonical_count": len(rows)}, minimum=1)
    assert split["a"] == ([2], [0])
    assert eligible["caries"]["a"]["positive_families"] == 1


def test_detector_holdout_includes_merged_box_sources():
    pytest.importorskip("ultralytics")
    from aidl_ml.detection.failure_detector import source_family_groups

    rows = [{"group": "a", "sources": ["a"], "references": {}},
            {"group": "b", "sources": ["b"], "references": {"a": []}},
            {"group": "c", "sources": ["c"], "references": {}}]
    assert source_family_groups(rows, "a") == {"a", "b"}


def test_teacher_proposals_preserve_unmatched_and_coarse_boxes():
    pytest.importorskip("ultralytics")
    from aidl_ml.detection.failure_detector import replace_matched

    boxes = [{"target": "caries", "source": "hibogi", "box": [0, 0, .2, .2]},
             {"target": "caries", "source": "hibogi", "box": [.6, .6, .8, .8]},
             {"target": "gingivitis", "source": "ods", "box": [0, .2, 1, .4]}]
    proposals = [{"target": "caries", "box": [0, 0, .18, .18], "score": .8}]
    revised, changes = replace_matched(boxes, proposals)
    assert len(revised) == len(boxes) and len(changes) == 1
    assert revised[0]["box"] == proposals[0]["box"]
    assert revised[1:] == boxes[1:] and boxes[0]["box"] != revised[0]["box"]


def test_box_bank_matches_confidence_order_used_for_ap():
    pytest.importorskip("ultralytics")
    from aidl_ml.detection.failure_detector import match_scored_boxes

    refs = [{"target": "caries", "box": [0, 0, 1, 1]}]
    preds = [{"target": "caries", "box": [0, 0, 1, 1], "score": .6},
             {"target": "caries", "box": [0, 0, .9, .9], "score": .9}]
    matches, false_positives, missed = match_scored_boxes(refs, preds)
    assert matches[0][:2] == (0, 1)
    assert false_positives == [0] and not missed


def test_matched_pairs_do_not_reuse_families_or_predictions():
    pytest.importorskip("ultralytics")
    from aidl_ml.detection.failure_review import matched_pairs

    rows = [{"id": str(i), "group": str(i)} for i in range(12)]
    features = np.eye(12, dtype=np.float32)
    pairs = matched_pairs(rows, features, list(range(6)), list(range(6, 12)))
    assert len(pairs) == 6
    assert len({rows[b]["group"] for _, b, _ in pairs}) == 6
    assert all(rows[a]["group"] != rows[b]["group"] for a, b, _ in pairs)


def test_healthy_examples_are_all_zero_and_have_an_auxiliary_target():
    r = row("mio", "mio:1", "extra", [])
    r["label"] = "healthy"
    y, w = supervision(r)
    assert np.all(y[:-1] == 0)
    assert np.all(w[:-1] == 1)
    assert y[-1] == w[-1] == 1
    r = row("a", "a:1", "train", ["gingivitis"])
    y, w = supervision(r, hard=True)
    assert y[-1] == 0 and w[-1] == 1
    assert w[CLASSES.index("caries")] == 1


def test_positive_only_source_does_not_report_perfect_ap():
    rows = [row("a", "g", "valid", ["caries"])]
    scores = np.full((1, 1, len(CLASSES)), .8)
    result = evaluation(rows, [0], scores, {"caries": {"source": "a"}}, ["baseline"], [42])[0]
    assert result["summary"]["ap"] is None
    assert result["summary"]["recall_at_0.5"]["mean"] == 1


def test_healthy_evaluation_reports_disease_cofire():
    rows = [dict(row("mio", "a", "extra", []), label="healthy"),
            dict(row("mio", "b", "extra", ["gingivitis"]), label="gingivitis")]
    scores = np.zeros((1, 2, len(CLASSES)+1), dtype=np.float32)
    scores[0, 0, -1] = scores[0, 0, 0] = .8
    result = healthy_evaluation(rows, [0, 1], scores, ["healthy_class"], [42])[0]
    assert result["healthy_and_disease_at_0.5"]["mio_healthy"] == 1
    assert result["healthy_and_disease_at_0.5"]["mio_gingivitis"] == 0


def test_classifier_masks_unknown_healthy_targets(monkeypatch):
    from aidl_ml.detection import image_classifier

    monkeypatch.setattr(image_classifier, "image_tensor", lambda *args: None)
    rows = [{"path": "unused", "positive": [], "ambiguous": [], "healthy_target": 1},
            {"path": "unused", "positive": ["gingivitis"], "ambiguous": [], "healthy_target": 0},
            {"path": "unused", "positive": ["caries"], "ambiguous": []}]
    data = image_classifier.ImageDataset(rows, 224, healthy_class=True)
    assert [float(data[i][1][-1]) for i in range(3)] == [1, 0, 0]
    assert [float(data[i][2][-1]) for i in range(3)] == [1, 1, 0]


def test_ambiguous_combined_label_is_masked_in_box_scoring():
    pytest.importorskip("ultralytics")
    from aidl_ml.detection.failure_detector import scored_record

    ref = {"target": "calculus", "source": "dental_dataset", "mapping": "combined_label_as_calculus"}
    pred = {"target": "calculus", "score": .9, "box": [0, 0, 1, 1]}
    result = scored_record({"references": [ref], "predictions": [pred]})
    assert not result["references"] and not result["predictions"]
    assert result["masked_classes"] == ["calculus"]


def test_recognition_chart_handles_unscored_classes(tmp_path):
    pytest.importorskip("ultralytics")
    from xml.etree import ElementTree

    from aidl_ml.detection.failure_review import recognition_chart

    output = tmp_path / "recognition.svg"
    recognition_chart([{"class": "caries", "recipe": "baseline", "mean_source_ap": .7, "seed_std": .02}], output)
    root = ElementTree.parse(output).getroot()
    assert "No independent AP" in " ".join(root.itertext())
