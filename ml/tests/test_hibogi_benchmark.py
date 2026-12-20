"""Check box matching, ranking policies and the source annotation join."""

import json
import random
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_hibogi_benchmark import (
    coco_metrics,
    operating_metrics,
    select_predictions,
    tune_on_pilot,
)
from prepare_hibogi_benchmark import cohort


def test_matching_ranking_and_negative_images():
    refs = {1: [{"box": (10, 10, 30, 30), "grade": "D5"}]}
    raw = [{"box": (10, 10, 30, 30), "score": 0.9, "canonical_class": "caries"},
           {"box": (10, 10, 30, 30), "score": 0.8, "canonical_class": "caries"}]
    pred = {1: select_predictions(raw, "query_all"),
            2: select_predictions([{"box": (0, 0, 5, 5), "score": 0.4}], "query_all")}
    metrics = operating_metrics({1, 2}, pred, refs, 0.5)
    assert (metrics["tp"], metrics["fp"], metrics["fn"]) == (1, 2, 0)
    assert metrics["precision"] == 1 / 3
    assert len(select_predictions(raw, "nms")) == 1
    assert select_predictions(raw, "strict", 0.85)[0]["score"] == 0.9
    assert cohort([("D0", [])]) == "d0"
    assert cohort([("D3", []), ("D6", [])]) == "severe"


def test_coco_perfect_if_available():
    import pytest

    pytest.importorskip("pycocotools")
    images = {1: {"id": 1, "width": 100, "height": 100}}
    refs = {1: [{"bbox": [10, 10, 20, 20], "grade": "D5"}]}
    preds = {1: [{"box": [10, 10, 30, 30], "rank": 0.9}]}
    result = coco_metrics({1}, images, preds, refs)
    assert result["ap50"] > 0.99
    assert result["ap50_95"] > 0.99
    assert coco_metrics({1}, images, {1: []}, refs)["ap50"] == 0


def test_threshold_selection_uses_only_pilot():
    refs = {1: [{"box": (10, 10, 30, 30), "grade": "D5"}],
            2: [{"box": (10, 10, 30, 30), "grade": "D5"}]}
    rows = {1: {"predictions": [{"box": (10, 10, 30, 30), "score": 0.8},
                               {"box": (0, 0, 5, 5), "score": 0.2}]},
            2: {"predictions": [{"box": (0, 0, 5, 5), "score": 0.9}]}}
    result = tune_on_pilot({1}, {2}, rows, refs, "query_all")
    assert result["selected_threshold"] == 0.8
    assert result["remainder_iou50"]["f1"] == 0


def test_prepare_matches_drive_bytes(tmp_path):
    rng = random.Random(42)
    data = []
    for _ in range(3):
        with Image.frombytes("RGB", (64, 64), rng.randbytes(64 * 64 * 3)) as image, BytesIO() as stream:
            image.save(stream, format="PNG")
            data.append(stream.getvalue())
    source, drive = tmp_path / "source.zip", tmp_path / "drive.zip"
    with ZipFile(source, "w") as archive:
        for split in ("train", "valid", "test"):
            images, annotations = [], []
            if split == "train":
                for i, grade in enumerate(("D5", "D2", "D0"), 1):
                    name = f"{i}.png"
                    archive.writestr(f"{split}/{name}", data[i - 1])
                    images.append({"id": i, "file_name": name, "width": 64, "height": 64})
                    annotations.append({"image_id": i, "category_id": i, "bbox": [5, 5, 10, 10]})
            archive.writestr(f"{split}/_annotations.coco.json", json.dumps({
                "images": images, "annotations": annotations,
                "categories": [{"id": 1, "name": "D5"}, {"id": 2, "name": "D2"}, {"id": 3, "name": "D0"}],
            }))
    with ZipFile(drive, "w") as archive:
        archive.writestr("caries/1.png", data[0])
    output = tmp_path / "benchmark"
    subprocess.run([sys.executable, str(ROOT / "scripts/prepare_hibogi_benchmark.py"), "--drive-zip", str(drive),
                    "--source-zip", str(source), "--output", str(output), "--controls", "1"], check=True)
    manifest = json.loads((output / "manifest.json").read_text())["images"]
    assert {r["cohort"] for r in manifest} == {"drive", "mild", "d0"}
    assert len(json.loads((output / "reference.coco.json").read_text())["annotations"]) == 2
