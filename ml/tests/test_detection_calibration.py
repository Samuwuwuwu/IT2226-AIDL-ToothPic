import json
import sys
from types import SimpleNamespace

import pytest

from aidl_ml.detection import CLASSES
from aidl_ml.detection.calibration import class_score, normalize, score_thresholds, sweep
from aidl_ml.detection import calibration


def row(ident, positives, scope, scores):
    return {"image_id": ident, "positive_classes": positives, "coverage_assumed": scope, "max_scores": scores}


def test_unknowns_do_not_count_as_false_positives():
    records = [row("a", ["caries"], [], {"caries": .2}),
               row("b", [], ["caries"], {"caries": .3}),
               row("c", [], [], {"caries": .9})]
    result = class_score(records, "caries", .25)
    assert (result["tp"], result["fp"], result["fn"], result["unknown"]) == (0, 1, 1, 1)
    assert result["unknown_predictions"] == 1
    assert class_score(records, "caries", .2)["f2"] == pytest.approx(5 / 6)


def test_sweep_selects_per_class_and_falls_back_for_unsupported_classes():
    records = [row("a", ["caries"], ["caries"], {"caries": .2}),
               row("b", [], ["caries"], {"caries": .1})]
    choices, rows = sweep(records)
    assert len(rows) == 700
    assert choices["f2"]["caries"] == .2
    assert choices["f2"]["plaque"] == .25
    result = score_thresholds(records, choices["f2"])
    assert result["classes"]["caries"]["f2"] == 1
    with pytest.raises(ValueError):
        score_thresholds(records, {"caries": .2})


def test_normalize_censors_missing_scores_and_rejects_invalid_values():
    record = normalize(row("a", ["caries"], [], {"caries": .5}))
    assert list(record["max_scores"]) == list(CLASSES)
    assert record["max_scores"]["plaque"] is None
    with pytest.raises(ValueError):
        normalize(row("b", [], [], {"caries": float("nan")}))


def test_frozen_test_cannot_run_twice(tmp_path, monkeypatch):
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"checkpoint")
    frozen = tmp_path / "frozen.json"
    monkeypatch.setattr(calibration, "dataset_hashes", lambda _: {"dataset": "fixed"})
    monkeypatch.setattr(calibration, "validate_view", lambda _: None)
    monkeypatch.setattr(calibration, "version", lambda _: "test")
    frozen.write_text(json.dumps({
        "version": 1, "checkpoint_sha256": calibration.sha(checkpoint),
        "dataset_hashes": {"dataset": "fixed"}, "objective": "f2",
        "thresholds": dict.fromkeys(CLASSES, .1),
        "inference": {"confidence_floor": calibration.FLOOR, "imgsz": 640, "device": "0",
                      "batch": 1, "ultralytics": "test", "torch": "test", **calibration.INFERENCE},
    }))
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(
        YOLO=lambda _: SimpleNamespace(names=dict(enumerate(CLASSES)))))
    calls = []

    def predictions(*args):
        calls.append(args)
        yield row("test", ["caries"], ["caries"], {"caries": .2})

    monkeypatch.setattr(calibration, "image_records", predictions)
    calibration.test_once(frozen, checkpoint, tmp_path / "data.yaml", tmp_path / "first")
    with pytest.raises(FileExistsError):
        calibration.test_once(frozen, checkpoint, tmp_path / "data.yaml", tmp_path / "second")
    assert len(calls) == 1
