import importlib
from pathlib import Path

import pytest


@pytest.fixture
def snapshot(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts" / "dental"))
    return importlib.import_module("plot_dental_metric_snapshot")


def test_f1_and_class_rows(snapshot):
    assert snapshot.f1(.5, .25) == pytest.approx(1 / 3)
    assert snapshot.f1(0, 0) == 0
    image = {"positive_images": 4, "tp": 3, "fn": 1, "unknown": 5,
             "unknown_predictions": 2, "recall": .75}
    box = {"precision": .5, "recall": .25, "ap50": .2, "ap50_95": .1}
    report = {"image_level": {"classes": {c: image for c in snapshot.CLASSES}},
              "overall": {"classes": {c: box for c in snapshot.CLASSES}}}
    rows = list(snapshot.class_rows(report))
    assert len(rows) == 7
    assert rows[0]["image_recall"] == .75
    assert rows[0]["box_f1"] == pytest.approx(1 / 3)


def test_confusion_matrix_requires_background_row_and_column(snapshot, tmp_path):
    with pytest.raises(ValueError):
        snapshot.box_confusion({"confusion_matrix": [[0]]}, tmp_path / "bad.png")
    matrix = [[0] * 8 for _ in range(8)]
    matrix[1][0] = 2
    snapshot.box_confusion({"confusion_matrix": matrix}, tmp_path / "matrix.png")
    assert (tmp_path / "matrix.png").is_file()
