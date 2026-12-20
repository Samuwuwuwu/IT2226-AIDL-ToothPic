import json

import pytest

from aidl_ml.detection.cross_source import compare
from aidl_ml.detection.geometry import loose_pairs, projection_expansion


def test_center_recovery_is_same_class_and_one_to_one():
    refs = [{"target": "caries", "box": [0.4, 0.4, 0.6, 0.6]}]
    preds = [{"target": "caries", "box": [0.2, 0.2, 0.8, 0.8]},
             {"target": "caries", "box": [0.3, 0.3, 0.7, 0.7]},
             {"target": "calculus", "box": [0.4, 0.4, 0.6, 0.6]}]
    pairs = loose_pairs(refs, preds, [0, 1, 2], [0])
    assert len(pairs) == 1
    assert pairs[0]["prediction"] == 1
    assert pairs[0]["area_ratio"] == pytest.approx(4)


def test_projection_envelope_expansion():
    identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    rotated = [[1, -1, 0], [1, 1, 0], [0, 0, 1]]
    assert projection_expansion([0, 0, 1, 1], identity) == pytest.approx(1)
    assert projection_expansion([0, 0, 1, 1], rotated) == pytest.approx(2)


def test_cross_source_uses_shared_validation_families(tmp_path):
    box = {"target": "caries", "kind": "source_yolo", "box": [0.4, 0.4, 0.6, 0.6]}
    row = {"image_id": "x", "evidence": [
        {"source": "a", "name": "a.jpg", "projected": [box]},
        {"source": "b", "name": "b.jpg", "projected": [box]}]}
    path = tmp_path / "registry.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf8")
    groups, _, count = compare(path, {"x"})
    assert count == 1
    assert groups["a / b / caries"]["iou50"] == 1
    assert compare(path, set())[2] == 0
