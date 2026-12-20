import hashlib
import json
from pathlib import Path

import pytest

from aidl_ml.detection.agreement_split import (
    SPLITS, build_split, disagreement_flags, export_view, read_split, validate_view,
)
from aidl_ml.detection.data import sha
from aidl_ml.detection.image_metrics import summarize_images
from aidl_ml.detection.label_view import label_paths
from aidl_ml.detection.train import subset_yaml, validate_training_yaml


def annotation(target, source, box=(.1, .1, .4, .4)):
    return {"target": target, "source": source, "source_image": source,
            "box": list(box), "kind": "source_yolo"}


def test_disagreement_requires_different_sources():
    a = annotation("calculus", "lesi")
    b = annotation("tooth_discoloration", "kaggle")
    flags = disagreement_flags([a, b], [], {"evidence": []})
    assert any(f["reason"] == "possible_label_conflict" for f in flags)
    b["source"] = "lesi"
    assert not disagreement_flags([a, b], [], {"evidence": []})


def test_extent_disagreement_requires_cross_source_containment():
    a = annotation("caries", "hibogi", (.2, .2, .3, .3))
    a["related_evidence"] = [{"source": "lesi", "box": [.1, .1, .5, .5]}]
    flags = disagreement_flags([a], [], {"evidence": []})
    assert any(f["reason"] == "source_extent_disagreement" for f in flags)
    a["related_evidence"][0]["source"] = "hibogi"
    assert not disagreement_flags([a], [], {"evidence": []})


def test_split_excludes_whole_family_and_view_detects_changes(tmp_path):
    parent, registry, output = tmp_path / "parent", tmp_path / "registry.jsonl", tmp_path / "split"
    parent.mkdir()
    entries = []
    image_hash = hashlib.sha256(b"image").hexdigest()
    for split in SPLITS:
        rows = []
        for bad in (False, True):
            ident = f"img_{split}_{int(bad)}"
            anns = [annotation("calculus", "lesi")]
            if bad:
                anns.append(annotation("tooth_discoloration", "kaggle"))
            evidence = [{"source": a["source"], "name": a["source_image"],
                         "projected": [a]} for a in anns]
            entries.append({"image_id": ident, "sha256": image_hash, "evidence": evidence})
            rows.append({"image_id": ident, "sha256": image_hash, "annotations": anns,
                         "supervision": "source_positive_only"})
        (parent / (split + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in rows))
    registry.write_text("".join(json.dumps(r) + "\n" for r in entries))
    (parent / "run.json").write_text(json.dumps({
        "version": 3, "seed": 42, "registry_sha256": sha(registry),
        "files_sha256": {s + ".jsonl": sha(parent / (s + ".jsonl")) for s in SPLITS}}))
    summary = build_split(registry, parent, output)
    assert all(summary["counts"][s]["excluded_families"] == 1 for s in SPLITS)
    assert len(read_split(output)) == 3
    assert len((output / "excluded.jsonl").read_text().splitlines()) == 3
    base = tmp_path / "base"
    base.mkdir()
    (base / "export.json").write_text(json.dumps({
        "include_pseudo": False, "split_run_sha256": sha(parent / "run.json")}))
    for split in SPLITS:
        folder = base / "images" / split
        folder.mkdir(parents=True)
        for bad in (0, 1):
            (folder / f"img_{split}_{bad}.jpg").write_bytes(b"image")
    view = tmp_path / "view"
    export_view(output, base, view)
    validate_view(view / "dataset.yaml")
    subset = subset_yaml(view / "dataset.yaml", 1, 1, 42)
    validate_training_yaml(subset)
    assert (view / "subset_42_1_1_train.txt").read_text().strip().endswith("img_train_0.jpg")
    image = base / "images/test/img_test_0.jpg"
    image.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed source image"):
        validate_view(view / "dataset.yaml")
    image.write_bytes(b"image")
    with pytest.raises(ValueError):
        label_paths([image], base.resolve(), view)
    assert label_paths([image], base.resolve(), view, allow_test=True) == [
        str(view / "labels/test/img_test_0.txt")]
    (view / "labels/train/img_train_0.txt").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        validate_view(view / "dataset.yaml")
    (output / "valid.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="Changed split"):
        read_split(output)


def test_image_metrics_count_classes_once_and_keep_unknowns():
    rows = [
        {"image_id": "a", "positive_classes": ["caries"], "coverage_assumed": ["caries", "calculus"],
         "max_scores": {"caries": .9, "calculus": .8, "plaque": .7}},
        {"image_id": "b", "positive_classes": ["caries"], "coverage_assumed": ["caries"],
         "max_scores": {"caries": .1}},
    ]
    result = summarize_images(rows, .25)
    assert result["classes"]["caries"]["tp"] == 1
    assert result["classes"]["caries"]["fn"] == 1
    assert result["classes"]["caries"]["f1"] == pytest.approx(2 / 3)
    assert result["classes"]["calculus"]["fp"] == 1
    assert result["classes"]["plaque"]["unknown_predictions"] == 1
    assert result["classes"]["plaque"]["fp"] == 0
    with pytest.raises(ValueError, match="Duplicate"):
        summarize_images(rows + rows, .25)
