import json

import pytest
import yaml

from aidl_ml.detection import checkpoint_provenance, dataset_export, evaluate


def test_metrics_use_checkpoint_class_names_for_reference_counts():
    box = type("Box", (), {"ap_class_index": [1], "p": [0.5], "r": [0.25],
                           "ap50": [0.4], "ap": [0.2], "mp": 0.5, "mr": 0.25,
                           "map50": 0.4, "map": 0.2})()
    metrics = type("Metrics", (), {"box": box, "nt_per_class": [0, 13]})()

    report = evaluate.summarize(metrics, ["caries", "gingivitis"])

    assert report["classes"] == {"gingivitis": {
        "precision": 0.5, "recall": 0.25, "f1": 1 / 3, "ap50": 0.4,
        "ap50_95": 0.2, "reference_boxes": 13,
    }}


def test_evaluator_accepts_only_locked_v2_1_dataset_path(tmp_path, monkeypatch):
    root = tmp_path / "dental_canonical_v2_1"
    root.mkdir()
    dataset = root / "dataset.yaml"
    dataset.write_text(yaml.safe_dump({"path": str(root), "names": list(
        ("caries", "calculus", "hypodontia", "mouth_ulcer", "tooth_discoloration", "gingivitis", "plaque"))}))
    (root / "export.json").write_text(json.dumps({
        "policy": dataset_export.V2_POLICY,
        "dataset_version": "2.1",
        "derived_from": "D:/frozen/v2",
    }))
    (root / "provenance.json").write_text("{}")
    monkeypatch.setattr(dataset_export, "OFFICIAL_V2_1_ROOT", root)
    monkeypatch.setattr(dataset_export, "validate_export", lambda _root: {"verified": True})
    monkeypatch.setattr(checkpoint_provenance, "OFFICIAL_V2_1_ROOT", root)
    monkeypatch.setattr(checkpoint_provenance, "_verify_v2_1_lock", lambda: {"verified": True})

    config, actual_root, export, provenance = evaluate.load_frozen_dataset(dataset)

    assert actual_root == root.resolve()
    assert config["names"][-1] == "plaque"
    assert export["dataset_version"] == "2.1"
    assert provenance == {}
    other_root = tmp_path / "another_copy"
    other_root.mkdir()
    other_dataset = other_root / "dataset.yaml"
    other_dataset.write_text(yaml.safe_dump({"path": str(other_root)}))
    with pytest.raises(ValueError, match="exact frozen"):
        evaluate.load_frozen_dataset(other_dataset)
