import sys
from pathlib import Path

from aidl_ml.annotation.spatial import (
    anatomy_regions,
    region_halves,
    source_box,
    suppress,
    tiles,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_hibogi_spatial import choose_threshold, ranked, region_coverage
from run_hibogi_spatial import infer_variants


def test_tiles_cover_image_with_overlap():
    assert tiles((640, 640)) == [(0, 0, 384, 384), (256, 0, 640, 384),
                                (0, 256, 384, 640), (256, 256, 640, 640)]
    assert all(x1 < x2 and y1 < y2 for x1, y1, x2, y2 in tiles((1, 1)))


def test_crop_coordinates_are_clipped_and_translated():
    assert source_box((-5, 4, 110, 40), (20, 30, 120, 80)) == (20, 34, 120, 70)
    assert source_box((110, 0, 120, 5), (20, 30, 120, 80)) is None


def test_anatomy_halves_overlap_and_preserve_bounds():
    assert region_halves((10, 20, 110, 60)) == [(10, 20, 70, 60), (50, 20, 110, 60)]
    assert region_halves((10, 20, 50, 120)) == [(10, 20, 50, 80), (10, 60, 50, 120)]


def test_regions_use_scores_and_suppress_duplicates():
    predictions = [{"box": (10, 10, 30, 30), "score": 0.8},
                   {"box": (10, 10, 30, 30), "score": 0.7},
                   {"box": (100, 100, 120, 120), "score": 0.1}]
    assert len(suppress(predictions)) == 2
    assert anatomy_regions(predictions, (200, 200), threshold=0.2, limit=1)[0]["bounds"] == [6, 6, 34, 34]
    assert anatomy_regions(predictions, (200, 200), threshold=0.9, limit=8) == []


def test_crop_coverage_and_pilot_threshold():
    images = {1: {"width": 100, "height": 100}, 2: {"width": 100, "height": 100}}
    refs = {1: [{"box": (10, 10, 30, 30), "grade": "D5"}],
            2: [{"box": (50, 50, 70, 70), "grade": "D2"}]}
    regions = {1: {"mouth": [{"bounds": [0, 0, 40, 40]}]}, 2: {"mouth": []}}
    coverage = region_coverage({1, 2}, images, refs, regions, "mouth")
    assert coverage["fraction_at_least_80pct_visible"] == 0.5
    assert coverage["images_without_crops"] == 1
    rows = {1: {"predictions": [{"box": (10, 10, 30, 30), "score": 0.8}]},
            2: {"predictions": []}}
    predictions = ranked(rows, {1, 2})
    threshold, result = choose_threshold({1, 2}, predictions, refs)
    assert threshold == 0.8
    assert (result["tp"], result["fn"]) == (1, 1)


def test_grouped_crops_return_to_their_source_coordinates(monkeypatch):
    import run_hibogi_spatial as runner
    from PIL import Image

    class Teacher:
        def synchronize(self):
            pass

    calls = []

    def predict(_teacher, _name, images, query):
        calls.append((len(images), query))
        return [[{"box": (0, 0, 10, 10), "score": 0.8, "phrase": "caries"}] for _ in images]

    monkeypatch.setattr(runner, "predict_batch", predict)
    regions = {"dino": {1: {"mouth": [{"bounds": [20, 10, 80, 50]}]}}}
    with Image.new("RGB", (100, 60)) as image:
        rows = infer_variants(Teacher(), "dino", image, 1,
                              ["mouth_dino_visual", "halves_dino_visual"], regions, 3, True)
    assert len(calls) == 1 and calls[0][0] == 3
    assert rows["mouth_dino_visual"]["predictions"][0]["box"] == (20, 10, 30, 20)
    assert rows["halves_dino_visual"]["predictions"][1]["crop_index"] == 1
