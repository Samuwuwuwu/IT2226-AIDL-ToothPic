import json
from types import SimpleNamespace

import pytest
import yaml

from aidl_ml.detection import checkpoint_provenance, dataset_export, evaluate
from aidl_ml.detection.image_metrics import observed_source_scopes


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


def test_detector_source_scopes_do_not_treat_normal_controls_as_box_sources():
    provenance = {
        "normal-1": {"split": "test", "source_annotations": [],
                     "normal_control": True, "sources": ["school_normal"]},
        "caries-1": {"split": "test", "source_annotations": [
            {"source": "sonata", "target": "caries"}], "normal_control": False,
                     "sources": ["sonata"]},
    }

    assert observed_source_scopes(provenance, "test", ["caries"]) == {"sonata": ["caries"]}


def test_evaluate_accepts_six_output_checkpoint_on_seven_class_v2_1_schema(tmp_path, monkeypatch):
    names = ["caries", "calculus", "hypodontia", "mouth_ulcer",
             "tooth_discoloration", "gingivitis", "plaque"]
    root = tmp_path / "export"
    root.mkdir()
    dataset = root / "dataset.yaml"
    dataset.write_text(yaml.safe_dump({"path": str(root), "names": names}))
    (root / "export.json").write_text(json.dumps({
        "policy": dataset_export.V2_POLICY, "dataset_version": "2.1"}))
    (root / "provenance.json").write_text("{}")
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"checkpoint")
    export = {"policy": dataset_export.V2_POLICY, "dataset_version": "2.1",
              "files_sha256": {"manifest.jsonl": "manifest", "provenance.json": "provenance"}}
    config = {"path": str(root), "names": names, "val": "valid.txt"}
    box = SimpleNamespace(ap_class_index=[0], p=[0.5], r=[0.25], ap50=[0.4], ap=[0.2],
                          mp=0.5, mr=0.25, map50=0.4, map=0.2)
    metrics = SimpleNamespace(box=box, nt_per_class=[1] * 6,
                              confusion_matrix=SimpleNamespace(matrix=None))

    class FakeYOLO:
        def __init__(self, _path):
            pass

        def val(self, **_kwargs):
            return metrics

    FakeYOLO.names = dict(enumerate(names[:6]))

    import ultralytics
    monkeypatch.setattr(ultralytics, "YOLO", FakeYOLO)
    monkeypatch.setattr(evaluate, "load_frozen_dataset",
                        lambda _dataset: (config, root, export, {}))
    monkeypatch.setattr(checkpoint_provenance, "verify_checkpoint", lambda _checkpoint: {})

    result = evaluate.evaluate(checkpoint, dataset, "val", tmp_path / "report", "cpu", 640,
                               2, False, image_level=False)

    assert result["active_classes"] == names[:6]
    assert result["manifest_sha256"] == "manifest"
