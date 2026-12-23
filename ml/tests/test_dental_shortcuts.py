import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("cv2")

from aidl_ml.detection import CLASSES
from aidl_ml.detection.classifier_transfer import (
    hard_negative_views,
    mio_zero_views,
    scoped_views,
    training_record,
)
from aidl_ml.detection.shortcut_study import (
    auc,
    balanced_weights,
    confounds,
    fraction_group,
    gray_world,
    matched_mio,
    metric,
    paired_source_examples,
    targets,
)
from aidl_ml.detection.source_forensics import (
    balance,
    cohort,
    pairwise_conditions,
    transform,
)


def row(source="ods", positive=(), evidence=None, **extra):
    return {"id": source, "source": source, "positive": list(positive), "ambiguous": [],
            "evidence": evidence or {}, **extra}


def test_ods_calculus_is_masked_without_erasing_other_labels():
    r = row(positive=("calculus", "plaque"), evidence={"calculus": ["ods"], "plaque": ["ods"]})
    y, w = targets(r, "curated_balanced")
    assert w[CLASSES.index("calculus")] == 0
    assert y[CLASSES.index("plaque")] == w[CLASSES.index("plaque")] == 1
    r["evidence"]["calculus"].append("lesi")
    assert targets(r, "curated_balanced")[0][CLASSES.index("calculus")] == 1


def test_mio_supervises_gingivitis_only():
    y, w = targets(row("mio"), "curated_balanced_extra")
    assert y.sum() == 0
    assert w.sum() == 1
    assert w[CLASSES.index("gingivitis")] == 1


def test_plaque_candidate_does_not_label_other_conditions():
    y, w = targets(row("teeth_detection", ("plaque",)), "curated_balanced_extra")
    assert y.sum() == w.sum() == 1
    assert y[CLASSES.index("plaque")] == 1


def test_source_metrics_and_group_splits():
    assert auc([0.5, 0.5], [0, 1]) == pytest.approx(.5)
    assert auc([0.1, 0.9], [0, 1]) == 1
    assert auc([0.1], [0]) is None
    assert metric([.9, .7, .1], [1, 0, 1])["f1_at_0.5"] == .5
    assert fraction_group("mio:001") == fraction_group("mio:001")
    rows = [row("a", ("caries",), {"caries": ["a"]})] * 4 + [row("b", ("caries",), {"caries": ["b"]})]
    assert balanced_weights(rows)[-1] > balanced_weights(rows)[0]
    assert confounds(rows)["caries"]["largest_source_share"] == .8


def test_visual_matching_avoids_same_prefix():
    rows = [{"id": str(i), "group": g, "label": label} for i, (g, label) in enumerate(
        (("a", "gingivitis"), ("a", "healthy"), ("b", "healthy")))]
    x = np.array([[1., 0.], [1., 0.], [.8, .2]], dtype=np.float32)
    scores = np.zeros((3, len(CLASSES)), dtype=np.float32)
    scores[0, CLASSES.index("gingivitis")] = .9
    assert matched_mio(rows, x, scores)["ranking_accuracy"] == 1


def test_source_pairs_use_distinct_families_and_supported_labels():
    rows = [row("a", ("caries",), {"caries": ["a"]}, id=f"p{i}", group=f"p{i}") for i in range(5)]
    rows += [row("a", id=f"n{i}", group=f"n{i}") for i in range(5)]
    x = np.ones((10, 2), dtype=np.float32)
    scores = np.zeros((10, len(CLASSES)), dtype=np.float32)
    scores[:5, CLASSES.index("caries")] = .8
    result = paired_source_examples(rows, x, scores)["caries"]["pooled"]
    assert result["pairs"] == 5
    assert result["ranking_accuracy"] == 1


def test_gray_world_handles_black_and_balances_channels():
    from PIL import Image

    black = Image.new("RGB", (2, 2))
    assert gray_world(black).getpixel((0, 0)) == (0, 0, 0)
    red = Image.new("RGB", (2, 2), (120, 60, 30))
    channels = gray_world(red).getpixel((0, 0))
    assert max(channels) - min(channels) <= 1


def test_transfer_record_scopes_mio_and_preserves_negatives():
    r = row("mio", negative=["gingivitis"], group="mio:1")
    record = training_record(r, "photo.jpg")
    assert record["negative"] == ["gingivitis"]
    assert "gingivitis" not in record["ambiguous"]
    assert set(record["ambiguous"]) == set(CLASSES) - {"gingivitis"}


def test_scoped_views_keep_original_draws_and_only_change_mio_labels():
    train = [row("a", ("caries",), id="a"), row("b", ("gingivitis",), id="b")]
    extras = [row("mio", ("gingivitis",), id="m"), row("school_normal", id="s")]
    records = {r["id"]: training_record({**r, "group": r["id"]}, r["id"]) for r in train + extras}
    views = scoped_views(train, extras, records)
    control, candidate = views["baseline"], views["candidates"]
    assert control[:2] == candidate[:2]
    assert len(control) == len(candidate) == 3
    assert control[-1]["id"] == candidate[-1]["id"] == "m"
    assert set(control[-1]["ambiguous"]) == set(CLASSES)
    assert candidate[-1]["positive"] == ["gingivitis"]
    assert set(candidate[-1]["ambiguous"]) == set(CLASSES) - {"gingivitis"}


def test_hard_negatives_strengthen_single_positives_and_school_only():
    train = [row("a", ("caries",), id="a"), row("b", ("caries", "plaque"), id="b")]
    extras = [row("school_normal", id="s")]
    records = {r["id"]: training_record({**r, "group": r["id"]}, r["id"], curated=False)
               for r in train + extras}
    views = hard_negative_views(train, extras, records)
    assert set(views["candidates"][-1]["negative"]) == set(CLASSES)
    assert views["baseline"][-1]["negative"] == []
    for control, candidate in zip(views["baseline"][:-1], views["candidates"][:-1], strict=True):
        assert control["id"] == candidate["id"]
        if len(candidate["positive"]) == 1:
            assert set(candidate["negative"]) == set(CLASSES) - set(candidate["positive"])
        else:
            assert candidate["negative"] == []


def test_source_cohort_never_selects_test_and_balances_signatures():
    rows = []
    for source in ("a", "b"):
        for split, count in (("train", 22), ("valid", 6), ("test", 2)):
            for i in range(count):
                rows.append(row(source, ("caries",), split=split, id=f"{source}:{split}:{i}"))
    selected, sources = cohort(rows)
    assert sources == ["a", "b"]
    assert all(rows[i]["split"] != "test" for i in selected)
    balanced = balance(rows, selected, signature=True)
    assert len(balanced) == len(selected)


def test_forensic_views_keep_tensor_shape():
    from PIL import Image

    r = row(id="sample")
    im = Image.new("RGB", (320, 180), (140, 80, 50))
    for view in ("white_balance", "crop", "square", "white_balance_crop", "geometry", "photometry"):
        assert transform(im, view, r).shape == (3, 224, 224)


def test_mio_all_zero_changes_only_healthy_examples():
    train = [row("a", ("caries",), id="a")]
    extras = [row("mio", id="h", label="healthy", negative=["gingivitis"]),
              row("mio", ("gingivitis",), id="g", label="gingivitis")]
    records = {r["id"]: training_record({**r, "group": r["id"]}, r["id"]) for r in train + extras}
    views = mio_zero_views(train, extras, records)
    assert views["baseline"][0] == views["candidates"][0]
    assert views["candidates"][1]["positive"] == []
    assert set(views["candidates"][1]["negative"]) == set(CLASSES)
    assert views["candidates"][2] == views["baseline"][2]


def test_pairwise_probe_balances_sources_without_using_test(monkeypatch):
    rows = [row(source, ("caries",), id=f"{source}:{split}:{i}", split=split)
            for source in ("a", "b") for split, n in (("train", 15), ("valid", 5), ("test", 3))
            for i in range(n)]
    def check_probe(x, rows, train, valid, names):
        assert {rows[i]["split"] for i in train} == {"train"}
        assert {rows[i]["split"] for i in valid} == {"valid"}
        assert len(train) == 30 and len(valid) == 10
        return {"accuracy": 1.0}

    monkeypatch.setattr("aidl_ml.detection.source_forensics.source_probe", check_probe)
    result = pairwise_conditions({"original": np.zeros((len(rows), 2))}, rows)
    assert result["caries"][0]["sources"] == ["a", "b"]
