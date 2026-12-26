import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from aidl_ml.detection import CLASSES
from aidl_ml.detection.audit import audit
from aidl_ml.detection.data import SOURCE_SCOPES, yolo_line
from aidl_ml.detection.train import digest, subset_yaml, validate_resume, validate_training_yaml


def test_yolo_geometry_and_stable_class_order():
    assert yolo_line("hypodontia", [0.1, 0.2, 0.5, 0.8]) == (
        "2 0.30000000 0.50000000 0.40000000 0.60000000")
    for box in ([0, 0, 0, 1], [-1, 0, 1, 1], [0, 0, 2, 1]):
        with pytest.raises(ValueError):
            yolo_line("caries", box)
    assert all(set(scope) <= set(CLASSES) for scope in SOURCE_SCOPES.values())


def test_subsets_cannot_cross_splits(tmp_path: Path):
    provenance = {}
    for split in ("train", "valid", "test"):
        folder = tmp_path / "images" / split
        folder.mkdir(parents=True)
        file = folder / f"img_{split}.jpg"
        file.touch()
        provenance[file.stem] = {"split": split}
    (tmp_path / "provenance.json").write_text(json.dumps(provenance))
    (tmp_path / "export.json").write_text(json.dumps({"include_pseudo": False}))
    dataset = tmp_path / "dataset.yaml"
    dataset.write_text(yaml.safe_dump({"path": str(tmp_path), "train": "images/train",
        "val": "images/valid", "test": "images/test", "names": list(CLASSES)}))
    subset = subset_yaml(dataset, 1, 1, 42)
    assert validate_training_yaml(subset) == tmp_path
    config = yaml.safe_load(subset.read_text())
    config["train"] = str(tmp_path / "images/test")
    subset.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="outside"):
        validate_training_yaml(subset)


def test_partial_loss_masks_unknown_negatives():
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    from aidl_ml.detection.partial import MaskedBCE

    loss = MaskedBCE()
    loss.coverage = torch.tensor([[1., 0., 0.]])
    scores = torch.zeros((1, 2, 3), requires_grad=True)
    targets = torch.tensor([[[0., 0., 1.], [0., 0., 0.]]])
    loss(scores, targets).sum().backward()
    assert scores.grad[0, 0, 0] > 0
    assert scores.grad[0, 0, 1] == 0
    assert scores.grad[0, 0, 2] < 0


def test_resume_rejects_changed_configuration(tmp_path):
    dataset = tmp_path / "dataset.yaml"
    dataset.write_text(yaml.safe_dump({"path": str(tmp_path)}), encoding="utf8")
    weights = tmp_path / "weights"
    weights.mkdir()
    args = SimpleNamespace(mode="partial", epochs=15, batch=16, imgsz=640, seed=42,
                           patience=15, save_period=10, allow_pseudo=False, data=dataset)
    settings = {k: v for k, v in vars(args).items() if k != "data"}
    (tmp_path / "experiment.json").write_text(json.dumps({
        "dataset_sha256": digest(dataset), "arguments": settings}), encoding="utf8")
    validate_resume(weights / "last.pt", dataset, args)
    args.batch = 8
    with pytest.raises(ValueError, match="batch"):
        validate_resume(weights / "last.pt", dataset, args)


def test_audit_rejects_changed_registry(tmp_path):
    registry = tmp_path / "registry.jsonl"
    registry.write_text("changed", encoding="utf8")
    (tmp_path / "run.json").write_text(json.dumps({"registry_sha256": "0" * 64}), encoding="utf8")
    with pytest.raises(ValueError, match="registry"):
        audit(tmp_path, tmp_path, registry)

def test_comparison_rejects_different_populations(tmp_path):
    from aidl_ml.detection.compare import compare

    paths = []
    for name, manifest in (("a", "one"), ("b", "two")):
        directory = tmp_path / name
        directory.mkdir()
        path = directory / "metrics.json"
        path.write_text(json.dumps({"split": "val", "manifest_sha256": manifest, "dataset_sha256": "yaml",
                                    "checkpoint_sha256": name, "overall": {}}))
        paths.append(path)
    with pytest.raises(ValueError, match="same frozen dataset"):
        compare(paths)


def test_box_summary_includes_class_and_macro_f1():
    from aidl_ml.detection.evaluate import summarize

    box = SimpleNamespace(ap_class_index=[0, 1], p=[.5, 1.], r=[1., .5], ap50=[.3, .4], ap=[.2, .3],
                          mp=.75, mr=.75, map50=.35, map=.25)
    result = summarize(SimpleNamespace(box=box, nt_per_class=[2, 3]))
    assert result["classes"]["caries"]["f1"] == pytest.approx(2 / 3)
    assert result["macro_f1"] == pytest.approx(2 / 3)


def test_compact_comparison_keeps_class_counts_and_marks_missing_image_metrics():
    from aidl_ml.detection.compare import compact

    box = {"map50": .3, "map50_95": .15, "macro_f1": .4, "classes": {
        "caries": {"ap50": .3, "ap50_95": .15, "f1": .4, "reference_boxes": 3}}}
    result = compact({"run": {"checkpoint_sha256": "a", "manifest_sha256": "b", "imgsz": 640,
                              "overall": box, "image_level": None, "image_level_closed_world_proxy": None}})
    assert result["run"]["classes"]["caries"]["reference_boxes"] == 3
    assert result["run"]["image_recall"] is None
