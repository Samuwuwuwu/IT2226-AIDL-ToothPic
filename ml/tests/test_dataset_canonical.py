import pytest

from aidl_ml.detection.dataset_export import validate_export, write_export
from aidl_ml.detection.dataset_families import photo_graph
from aidl_ml.detection.dataset_pipeline import assign_splits, build_records, validate_splits
from aidl_ml.detection.dataset_quality import originality, quality_decision
from aidl_ml.detection.image_metrics import summarize_images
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


def test_positive_only_metrics_do_not_invent_negatives():
    records = [{"image_id": "one", "positive_classes": ["caries"], "coverage_assumed": ["caries", "plaque"],
                "max_scores": {"caries": .8, "plaque": .9}}]
    result = summarize_images(records, .25, positive_only=True)
    assert result["classes"]["caries"]["recall"] == 1
    assert result["classes"]["plaque"]["unknown_predictions"] == 1
    assert result["micro"]["precision"] is None
    assert result["macro"]["f1"] is None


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
