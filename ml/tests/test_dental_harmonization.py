import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
from aidl_ml.detection import CLASSES
from aidl_ml.detection.label_harmonization import (
    image_supervision,
    local_annotations,
    supervision_role,
)


def annotation(target, source, mapping="source_mapping", box=None, **extra):
    return {"target": target, "source": source, "mapping": mapping,
            "box": box or [0.1, 0.1, 0.3, 0.3], **extra}


def test_combined_label_is_ambiguous_until_supported():
    combined = annotation("calculus", "dental_dataset", "combined_label_as_calculus")
    assert supervision_role(combined) == "ambiguous"
    assert image_supervision([combined]) == (set(), {"calculus"})
    assert local_annotations([combined]) is None
    supported = annotation("calculus", "lesi", merged_from=[combined])
    assert image_supervision([combined, supported]) == ({"calculus"}, set())
    assert local_annotations([supported])[0]["source"] == "lesi"


def test_local_view_excludes_whole_photo_with_unsupported_local_box():
    caries = annotation("caries", "hibogi")
    coarse = annotation("calculus", "ods")
    diffuse = annotation("gingivitis", "gingivitisseg")
    assert local_annotations([caries, coarse, diffuse]) is None
    assert local_annotations([caries, diffuse]) == [caries]
    assert image_supervision([coarse, diffuse]) == ({"calculus", "gingivitis"}, set())


def test_source_evidence_selects_the_supported_box():
    local = annotation("caries", "hibogi")
    coarse = annotation("caries", "dental_dataset", box=[0, 0, 1, 1], merged_from=[local])
    assert local_annotations([coarse]) == [local]
    assert supervision_role(annotation("hypodontia", "missing_tooth")) == "image"


def test_image_metrics_group_ties_and_mask_ambiguous_pairs():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from aidl_ml.detection.image_classifier import average_precision, score_predictions

    assert average_precision([(0.5, 1), (0.5, 0)]) == pytest.approx(0.5)
    assert average_precision([(0.7, 0)]) is None
    records = [{"positive": {"caries"}, "raw": {"caries"}, "ambiguous": set()},
               {"positive": set(), "raw": {"calculus"}, "ambiguous": {"calculus"}}]
    scores = [[0.8] * len(CLASSES), [0.2] * len(CLASSES)]
    result = score_predictions(records, scores)
    assert result["classes"]["calculus"]["scored_images"] == 1
    assert result["classes"]["caries"]["ap"] == 1
    assert score_predictions(records, scores, False)["classes"]["calculus"]["positive_images"] == 1
    with pytest.raises(ValueError):
        score_predictions(records, scores[:1])


def load_dental_script(name):
    path = Path(__file__).resolve().parents[2] / "scripts" / "dental" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_localization_view_matches_presentations_and_keeps_validation(tmp_path):
    pytest.importorskip("ultralytics")
    pilot = load_dental_script("experiment_dental_localization")
    a = annotation("caries", "hibogi")
    rows = {"train": [{"id": str(i), "group": str(i), "path": str(tmp_path / f"{i}.jpg"),
                       "mixed": [a], "gold": [a] if i < 2 else None} for i in range(5)],
            "valid": [{"id": "v", "group": "v", "path": str(tmp_path / "v.jpg"),
                       "mixed": [a], "gold": [a]}]}
    _, _, gold = pilot.prepare(tmp_path / "gold", rows, "gold")
    _, _, mixed = pilot.prepare(tmp_path / "mixed", rows, "mixed")
    assert gold["unique_train_images"] == 2
    assert mixed["unique_train_images"] == 5
    assert gold["presentations_per_epoch"] == mixed["presentations_per_epoch"] == 5
    assert (tmp_path / "gold" / "valid.txt").read_text() == (tmp_path / "mixed" / "valid.txt").read_text()


def test_source_auc_handles_ties_and_missing_outcomes():
    review = load_dental_script("review_dental_image_classifier")
    assert review.auc([(0.5, 0), (0.5, 1)]) == 0.5
    assert review.auc([(0.2, 0), (0.8, 1)]) == 1
    assert review.auc([(0.2, 1)]) is None


def test_image_inference_rejects_mismatched_run(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from aidl_ml.detection.image_inference import load_classifier

    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"not a checkpoint")
    report = {"checkpoint_sha256": "wrong", "harmonized": {"classes": list(CLASSES)}}
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(report), encoding="utf8")
    with pytest.raises(ValueError, match="checkpoint"):
        load_classifier(tmp_path, "cpu")
    report["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    report["harmonized"]["classes"] = list(reversed(CLASSES))
    path.write_text(json.dumps(report), encoding="utf8")
    with pytest.raises(ValueError, match="class order"):
        load_classifier(tmp_path, "cpu")
