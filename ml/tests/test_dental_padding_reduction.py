import sys
import hashlib
import json
from pathlib import Path

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from reduce_dental_padding import build, covered_boxes, orientation_matrix, rectified


def test_box_coverage_requires_distinct_same_class_matches():
    box = {"target": "caries", "box": [.1, .1, .3, .3]}
    other = {"target": "calculus", "box": [.1, .1, .3, .3]}
    assert covered_boxes([box], [box])
    assert not covered_boxes([box, box], [box])
    assert not covered_boxes([box], [other])


@pytest.mark.parametrize("code", range(8))
def test_orientation_maps_preview_coordinates(code):
    from audit_padded_photo_links import orient

    image = np.arange(25, dtype=np.uint8).reshape(5, 5)
    for y, x in ((0, 0), (1, 3), (4, 2)):
        p = orientation_matrix(code) @ [x / 4, y / 4, 1]
        assert orient(image, code)[round(p[1] * 4), round(p[0] * 4)] == image[y, x]


def test_unpadded_preview_preserves_normalized_coordinates():
    image = np.full((120, 160, 3), (70, 110, 170), np.uint8)
    ok, raw = cv2.imencode(".png", image)
    assert ok
    preview, transform = rectified(raw.tobytes(), None)
    assert preview.shape == (384, 384)
    assert np.array_equal(transform, np.eye(3))


def test_views_preserve_records_and_splits_without_touching_sources(tmp_path):
    from match_dental_photo_families import file_hash

    root, health = tmp_path / "parent", tmp_path / "health"
    root.mkdir()
    health.mkdir()

    def write(path, rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")

    rows = []
    for i, split in enumerate(("train", "valid", "test")):
        row = {"image_id": f"img_{i}", "split": split, "split_group_id": f"group_{i}",
               "primary_source": "example", "annotations": [{"target": "caries", "box": [.1, .1, .3, .3]}],
               "image_ref": {"path": "unused", "member": "unused"},
               "sha256": hashlib.sha256(str(i).encode()).hexdigest()}
        rows.append(row)
        write(root / f"{split}.jsonl", [row])
    write(root / "quality.jsonl", rows)
    (root / "run.json").write_text(json.dumps({"outputs": {
        p.name: file_hash(p) for p in root.glob("*.jsonl")}}), encoding="utf8")
    write(health / "metrics.jsonl", [{"image_id": r["image_id"],
          "flags": ["rotated_white"] if i == 0 else []} for i, r in enumerate(rows)])
    (health / "run.json").write_text(json.dumps({"parent_run_sha256": file_hash(root / "run.json"),
        "outputs": {"metrics.jsonl": file_hash(health / "metrics.jsonl")}}), encoding="utf8")
    output = tmp_path / "views"
    result = build(root, health, output, tmp_path / "results")
    assert result["strict"]["kept"]["records"] == 2
    assert result["family_preferred"]["kept"]["records"] == 3
    assert json.loads((output / "strict" / "valid.jsonl").read_text()) == rows[1]
    assert json.loads((root / "train.jsonl").read_text()) == rows[0]
    assert json.loads((output / "family_preferred" / "train.jsonl").read_text()) == rows[0]
