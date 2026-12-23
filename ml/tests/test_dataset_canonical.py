import pytest

from aidl_ml.detection.dataset_export import validate_export, write_export
from aidl_ml.detection.dataset_families import photo_graph
from aidl_ml.detection.dataset_pipeline import assign_splits, attach_school_pseudo, build_records, validate_splits
from aidl_ml.detection.dataset_quality import originality, quality_decision
from aidl_ml.detection.image_metrics import observed_source_scopes, summarize_images
from aidl_ml.detection.label_view import use_label_view


def metrics(**overrides):
    return {"width": 640, "height": 480, "white_fraction": 0, "dark_fraction": 0,
            "sharpness_laplacian": 10, "gray_std": 20, **overrides}


def test_broad_links_only_collapse_split_groups():
    pair = {"query": "a", "reference": "b", "correlation": .80, "inliers": 20,
            "inlier_fraction": .4, "overlap": [.4, .8]}
    photos, splits = photo_graph(["a", "b", "c"], [], [pair], [("b", "c")])
    assert sorted(map(sorted, photos)) == [["a"], ["b", "c"]]
    assert splits == [["a", "b", "c"]]


def test_quality_keeps_imperfect_and_rejects_extremes():
    assert quality_decision(metrics(sharpness_laplacian=3, gray_std=15)) == []
    assert quality_decision(metrics(white_fraction=.90)) == ["extreme_exposure"]
    color = {"warm_clipped": .04, "chroma_clipped": .06, "high_saturation": .35}
    assert quality_decision(metrics(), color) == ["extreme_warm_color_clipping"]
    assert quality_decision(metrics(), {**color, "warm_clipped": .001}) == []
    assert originality("photo.jpg", "oral_detector", {"oral_detector": ["Random rotation"]}) == "unverified"
    assert originality("photo.jpg", "ods", {}) == "source_native"


def allocate(units, seed):
    for i, unit in enumerate(units):
        unit["split"] = ("valid", "test", "train")[i % 3]
    return units


def row(i, origin):
    return {"status": "accepted", "image_id": "img_" + str(i), "split_group_id": "g" + str(i),
            "primary_source": "ods", "originality": origin,
            "annotations": [{"target": "caries", "box": [.1, .1, .4, .4], "source": "ods"}]}


def test_unverified_groups_stay_in_training():
    rows = [row(0, "unverified"), row(1, "source_native"), row(2, "source_native")]
    assign_splits(rows, allocate, 42)
    assert rows[0]["split"] == "train"
    assert {r["split"] for r in rows} == {"train", "valid", "test"}
    validate_splits(rows)
    rows[1]["split_group_id"] = rows[0]["split_group_id"]
    with pytest.raises(ValueError, match="cross-split"):
        validate_splits(rows)


def test_school_labels_are_training_only_and_keep_source_evidence():
    teacher = {"target": "caries", "box": [.1, .1, .4, .4], "source": "school_pseudo", "kind": "pseudo"}
    distinct = {**teacher, "box": [.6, .6, .9, .9]}
    merged = attach_school_pseudo(row(0, "source_native")["annotations"], [teacher, distinct])
    assert len(merged) == 2
    assert merged[0]["related_evidence"][0]["box"] == teacher["box"]
    assert merged[1]["kind"] == "pseudo"
    rows = [row(0, "source_native"), row(1, "source_native"), row(2, "source_native")]
    rows[0].update(annotations=[], pseudo_annotations=[teacher])
    rows[1]["pseudo_annotations"] = [distinct]
    assign_splits(rows, allocate, 42)
    assert rows[0]["split"] == "train"
    assert all(a.get("kind") != "pseudo" for r in rows if r["split"] != "train" for a in r["annotations"])
    assign_splits(rows, allocate, 42)
    before = [(r["split"], r["annotations"]) for r in rows]
    validate_splits(rows)
    assign_splits(rows, allocate, 42)
    assert [(r["split"], r["annotations"]) for r in rows] == before


def test_multiple_teacher_instances_do_not_collapse_into_one_broad_box():
    source = [{"target": "caries", "box": [.1, .1, .9, .9], "source": "ods"}]
    teachers = [{"target": "caries", "box": box, "source": "school_pseudo", "kind": "pseudo"}
                for box in ([.2, .2, .3, .3], [.6, .6, .7, .7])]
    merged = attach_school_pseudo(source, teachers)
    assert len(merged) == 3
    assert [a["kind"] for a in merged[1:]] == ["pseudo", "pseudo"]


def test_combined_source_labels_use_explicit_mapping():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    from audit_roboflow_candidates import target
    from build_dental_registry import canonical_class
    assert target("CariesTooth Decay") == "caries"
    assert target("Cavity") == "caries"
    assert canonical_class("CalculusTooth Stain") == ("calculus", "combined_label_as_calculus")
    assert target("Tooth") is None
    assert target("0") is None


def test_positive_only_metrics_do_not_invent_negatives():
    records = [{"image_id": "one", "positive_classes": ["caries"], "coverage_assumed": ["caries", "plaque"],
                "max_scores": {"caries": .8, "plaque": .9}}]
    result = summarize_images(records, .25, positive_only=True)
    assert result["classes"]["caries"]["recall"] == 1
    assert result["classes"]["plaque"]["unknown_predictions"] == 1
    assert result["micro"]["precision"] is None
    assert result["macro"]["f1"] is None
    proxy = summarize_images(records, .25, assume_unlabelled_negative=True)
    assert proxy["classes"]["plaque"]["fp"] == 1
    assert proxy["micro"]["f1"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="Choose"):
        summarize_images(records, .25, positive_only=True, assume_unlabelled_negative=True)


def test_source_evaluation_scopes_follow_the_exported_split():
    provenance = {
        "a": {"split": "valid", "source_annotations": [{"source": "new_source", "target": "caries"}]},
        "b": {"split": "test", "source_annotations": [{"source": "new_source", "target": "plaque"}]},
    }
    assert observed_source_scopes(provenance, "valid") == {"new_source": ["caries"]}
    assert observed_source_scopes(provenance, "test") == {"new_source": ["plaque"]}


def test_image_report_includes_new_sources(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    import yaml
    from aidl_ml.detection import CLASSES, image_metrics
    from aidl_ml.detection.dataset_export import POLICY

    (tmp_path / "export.json").write_text(json.dumps({"policy": POLICY, "files_sha256": {"manifest.jsonl": "x"}}))
    (tmp_path / "provenance.json").write_text(json.dumps({"a": {"split": "valid", "source_annotations": [
        {"source": "new_source", "target": "caries"}]}}))
    dataset = tmp_path / "dataset.yaml"
    dataset.write_text(yaml.safe_dump({"path": str(tmp_path)}))
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"fixture")
    records = [{"image_id": "a", "positive_classes": ["caries"], "coverage_assumed": ["caries"],
                "sources": ["new_source"], "max_scores": {"caries": .8}}]
    monkeypatch.setattr(image_metrics, "image_records", lambda *args: iter(records))
    model = SimpleNamespace(names=dict(enumerate(CLASSES)))
    report = image_metrics.evaluate_images(model, checkpoint, dataset, "val", tmp_path / "report", .25, "cpu", 640, 1, True)
    assert report["sources"]["new_source"]["classes"]["caries"]["recall"] == 1
    assert report["overall"]["micro"]["precision"] is None
    assert report["closed_world_proxy"]["classes"]["caries"]["tp"] == 1


def test_export_round_trip_and_tamper_detection(tmp_path):
    root = tmp_path / "export"
    root.mkdir()
    rows = [row(0, "source_native")]
    rows[0].update(split="train", sha256="abc", image_ref={}, coverage_assumed=["caries"])
    rows[0]["supervision"] = "source_positive_only"

    def materialize(_, record, destination):
        image = destination.with_suffix(".jpg")
        image.write_bytes(b"fixture")
        return image

    write_export(root, root, rows, materialize, None, [], {"seed": 42})
    assert validate_export(root)["images"] == 1
    (root / "labels/train/img_0.txt").write_text("wrong", encoding="utf8")
    with pytest.raises(ValueError, match="Changed labels"):
        validate_export(root)


def test_export_reuses_source_image_and_maps_labels(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "export"
    root.mkdir()
    source = tmp_path / "data/detection/v3_source/images/train/img_0.jpg"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"fixture")
    rows = [row(0, "source_native")]
    rows[0].update(split="train", sha256="abc", image_ref={}, coverage_assumed=["caries"])
    rows[0]["supervision"] = "source_positive_only"

    write_export(root, root, rows, lambda *_: source, None, [], {"seed": 42})
    assert validate_export(root)["images"] == 1
    assert not list((root / "images/train").iterdir())
    dataset = pytest.importorskip("ultralytics.data.dataset")
    original = dataset.img2label_paths
    with use_label_view(root / "dataset.yaml"):
        assert dataset.img2label_paths([str(source)]) == [str(root / "labels/train/img_0.txt")]
        with pytest.raises(ValueError, match="outside the canonical"):
            dataset.img2label_paths([str(tmp_path / "other.jpg")])
    assert dataset.img2label_paths is original
