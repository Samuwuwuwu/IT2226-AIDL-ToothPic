import json
import io
import sys
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from audit_roboflow_candidates import agreement, box_annotation, read_export, target
from finalize_roboflow_candidate_shards import read_parts
from summarize_roboflow_candidate_families import summarize


def lines(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")


def test_labels_and_geometry_are_conservative():
    assert target("missing-tooth") == "hypodontia"
    assert target("0") is None
    assert target("Cavity") == "caries"
    assert target("CariesTooth Decay") == "caries"
    assert target("CalculusTooth Stain") == "calculus"
    assert target("Tooth") is None
    assert box_annotation("caries", [-1, .2, .4, .8])["box"] == [0, .2, .4, .8]
    assert box_annotation("caries", [.8, .2, .4, .8]) is None
    a = {"target": "caries", "box": [0, 0, .5, .5]}
    ref = {**a, "source": "hibogi"}
    assert len(agreement([a, a], [ref])) == 1


def test_yolo_mixed_polygon_and_box_export():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("data.yaml", "names: [caries]\n")
        archive.writestr("train/images/a.jpg", b"image")
        archive.writestr("train/labels/a.txt", "0 .5 .5 .2 .4\n0 .1 .2 .7 .3 .4 .8\n0 .1 .2\n")
    with zipfile.ZipFile(buffer) as archive:
        rows, info = read_export("test", archive)
    assert rows[0]["boxes"][1]["box"] == [.1, .2, .7, .8]
    assert rows[0]["boxes"][1]["kind"] == "yolo_polygon_bounds"
    assert info["invalid_annotations"] == 1


def test_shards_reject_gaps_and_mismatched_inputs(tmp_path):
    config = {"registry_sha256": "r", "feature_metadata": {}, "archive_sha256": {}, "limit": None}
    for n in range(2):
        p = tmp_path / str(n)
        p.mkdir()
        (p / "run_config.json").write_text(json.dumps({**config, "query_range": [n, n + 1]}))
        lines(p / "query_results.jsonl", [{"candidate_index": n}])
    parts = [(str(tmp_path / "0"), 0, 1), (str(tmp_path / "1"), 1, 2)]
    assert len(read_parts(parts, 2)[0]) == 2
    with pytest.raises(ValueError):
        read_parts(parts[1:], 2)
    (tmp_path / "1" / "run_config.json").write_text(json.dumps({**config, "registry_sha256": "other"}))
    with pytest.raises(ValueError):
        read_parts(parts, 2)


def test_family_summary_deduplicates_and_withholds_inactive(tmp_path):
    registry = [{"image_id": "a"}, {"image_id": "b"}, {"image_id": "c"}]
    lines(tmp_path / "registry", registry)
    lines(tmp_path / "families", [{"family_id": "f", "members": ["a", "b"]},
                                  {"family_id": "g", "members": ["c"]}])
    a = {"target": "caries", "source": "hibogi", "box": [0, 0, .5, .5]}
    split = tmp_path / "split"
    split.mkdir()
    lines(split / "train.jsonl", [{"image_id": "a", "annotations": [a]}])
    lines(split / "valid.jsonl", [{"image_id": "b", "annotations": [a]}])
    lines(split / "test.jsonl", [])
    rows = [{"candidate_index": 0, "source": "new", "registry": {"index": 0, "transform": None},
             "candidate_links": [], "boxes": [{**a, "target": "plaque"}]},
            {"candidate_index": 1, "source": "new", "registry": {"index": 2, "transform": None},
             "candidate_links": [], "boxes": [{**a, "target": "plaque"}]}]
    lines(tmp_path / "matches", rows)
    result = summarize(tmp_path / "matches", tmp_path / "registry", tmp_path / "families", split)
    assert result["before"] == {"caries": 1}
    assert result["potential_additions"] == {"plaque": 1}
    assert result["families_crossing_active_splits"] == 1
    assert result["linked_inactive_groups_withheld"] == 1
    shortlist = summarize(tmp_path / "matches", tmp_path / "registry", tmp_path / "families", split, ["other"])
    assert shortlist["potential_additions"] == {}


def test_replacement_requires_all_active_family_representatives(tmp_path):
    lines(tmp_path / "registry", [{"image_id": "a"}, {"image_id": "b"}])
    lines(tmp_path / "families", [{"family_id": "f", "members": ["a", "b"]}])
    split = tmp_path / "split"
    split.mkdir()
    box = {"target": "caries", "source": "old", "box": [0, 0, .5, .5]}
    lines(split / "train.jsonl", [{"image_id": "a", "annotations": [box]}])
    lines(split / "valid.jsonl", [{"image_id": "b", "annotations": [box]}])
    lines(split / "test.jsonl", [])
    row = {"candidate_index": 0, "source": "new", "registry": {"index": 0,
           "transform": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}, "candidate_links": [], "boxes": [box]}
    lines(tmp_path / "matches", [row])
    result = summarize(tmp_path / "matches", tmp_path / "registry", tmp_path / "families", split)
    assert result["replacement_coverage"][0]["iou50_families"] == 1
    assert result["replacement_coverage"][0]["all_iou50_families"] == 0
    assert result["source_replacement_coverage"][0]["all_boxes_iou50_families"] == 0
