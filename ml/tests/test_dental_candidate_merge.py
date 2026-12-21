import sys
import json
from pathlib import Path

import pytest

pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from audit_dental_filter_bands import PROFILES, make_sample, profile, rejected, wilson
from merge_dental_candidates import geometry_conflict, project_one
from regroup_merged_dental import regroup
from aidl_ml.detection.data import export


def metrics(**changes):
    return {"high_saturation_fraction": .01, "white_fraction": .01, "dark_fraction": .01,
            "sharpness_laplacian": 100, "gray_std": 40, "min_side": 512, "grid_excess": 0, **changes}


def test_filter_profiles_are_nested_and_conservative():
    cases = [(metrics(), "none"), (metrics(grid_excess=4), "broad"),
             (metrics(high_saturation_fraction=.65), "balanced"),
             (metrics(dark_fraction=.90), "conservative")]
    for values, expected in cases:
        tier = profile(values)
        assert tier == expected
        flags = [rejected(tier, policy) for policy in PROFILES]
        assert flags == sorted(flags)
    assert profile(metrics(sharpness_laplacian=1, gray_std=40)) == "broad"


def test_band_sampling_is_order_independent_and_intervals_are_bounded():
    rows = [{"image_id": str(i), "metrics": metrics(high_saturation_fraction=i / 100)} for i in range(100)]
    _, bands, order = make_sample(rows, 42, 3, 4)
    _, _, reversed_order = make_sample(rows[::-1], 42, 3, 4)
    assert order == reversed_order
    assert sum(b["population"] for key, b in bands.items() if key.startswith("tier:")) == 100
    assert 0 <= wilson(0, 10)[0] <= wilson(0, 10)[1] <= 1


def test_geometry_does_not_union_separate_findings():
    a = {"target": "caries", "box": [0, 0, .8, .8]}
    b = {"target": "caries", "box": [.2, .2, .3, .3]}
    assert geometry_conflict([a], [b])
    assert not geometry_conflict([a], [{**b, "target": "calculus"}])
    assert project_one([a], [[1, 0, 0], [0, 1, 0], [0, 0, 1]])[0]["box"] == pytest.approx(a["box"])
    assert project_one([a], [[1, 0, 2], [0, 1, 0], [0, 0, 1]]) is None


def test_regroup_keeps_linked_records_in_one_split(tmp_path):
    root, audit, output = (tmp_path / name for name in ("root", "audit", "out"))
    root.mkdir()
    audit.mkdir()
    rows = []
    for i in range(12):
        rows.append({"image_id": f"img_{i:02}", "family_id": f"family_{i:02}",
                     "split_group_id": f"old_{i:02}", "split": "train", "sha256": str(i),
                     "image_ref": {}, "primary_source": "source", "metrics": metrics(), "flags": [],
                     "annotations": [{"target": "caries", "box": [0, 0, 1, 1], "source": "source"}]})
    (root / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for split in ("valid", "test"):
        (root / f"{split}.jsonl").write_text("")
    (root / "quality.jsonl").write_text("quality\n")
    (root / "run.json").write_text("{}")
    import hashlib
    digest = hashlib.sha256((root / "quality.jsonl").read_bytes()).hexdigest()
    (audit / "run.json").write_text(json.dumps({"quality_sha256": digest}))
    queries = [{"id": r["image_id"], "pairs": []} for r in rows]
    queries[1]["pairs"] = [{"query": "img_01", "reference": "img_00", "correlation": .99,
                            "inliers": 40, "inlier_fraction": .7, "overlap": [.9, .9]}]
    (audit / "queries.jsonl").write_text("".join(json.dumps(r) + "\n" for r in queries))
    summary = regroup(root, audit, output, 42)
    assert summary["photo_groups"] == 11
    result = [json.loads(line) for split in ("train", "valid", "test")
              for line in (output / f"{split}.jsonl").read_text().splitlines()]
    by_id = {r["image_id"]: r for r in result}
    assert by_id["img_00"]["split"] == by_id["img_01"]["split"]
    assert by_id["img_00"]["split_group_id"] == by_id["img_01"]["split_group_id"]


def test_experimental_export_requires_explicit_opt_in(tmp_path):
    (tmp_path / "run.json").write_text(json.dumps({"policy": "experimental_regrouped_candidates_v1", "outputs": {}}))
    with pytest.raises(ValueError, match="explicitly enable"):
        export(tmp_path, tmp_path / "out")


def test_experimental_export_preserves_source_and_geometry(tmp_path):
    import hashlib
    import io
    import zipfile
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(buffer, format="PNG")
    image = buffer.getvalue()
    archive = tmp_path / "images.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("image.png", image)
    split_dir = tmp_path / "split"
    split_dir.mkdir()
    hashes = {}
    for i, split in enumerate(("train", "valid", "test")):
        row = {"image_id": f"img_{i}", "sha256": hashlib.sha256(image).hexdigest(),
               "image_ref": {"type": "zip", "path": str(archive), "member": "image.png"},
               "supervision": "source_positive_only", "annotations": [
                   {"target": "hypodontia", "box": [.1, .2, .4, .6], "source": "missing_tooth"}]}
        path = split_dir / f"{split}.jsonl"
        path.write_text(json.dumps(row) + "\n", encoding="utf8")
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (split_dir / "run.json").write_text(json.dumps({"policy": "experimental_regrouped_candidates_v2",
                                                   "outputs": hashes}), encoding="utf8")
    output = tmp_path / "export"
    export(split_dir, output, allow_experimental=True)
    assert (output / "images/train/img_0.png").read_bytes() == image
    assert (output / "labels/train/img_0.txt").read_text().split() == ["2", "0.25000000", "0.40000000", "0.30000000", "0.40000000"]
    provenance = json.loads((output / "provenance.json").read_text())
    assert provenance["img_0"]["coverage_assumed"] == ["hypodontia"]
