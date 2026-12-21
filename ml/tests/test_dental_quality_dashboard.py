import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/build_dental_quality_dashboard.py"
SPEC = importlib.util.spec_from_file_location("quality_dashboard", SCRIPT)
dashboard = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(dashboard)


def test_histogram_boundaries_and_counts():
    bins = dashboard.histogram([0, .1, .1, .5, 1], [0, .1, .5, 1])
    assert [b["count"] for b in bins] == [1, 2, 1, 1]
    assert bins[-1]["upper"] is None
    with pytest.raises(ValueError):
        dashboard.histogram([-.1], [0, .5])


def test_group_counts_and_overlapping_flags():
    def row(group, split, labels):
        return {"split_group_id": group, "split": split, "primary_source": "source",
                "annotations": [{"target": c, "source": "source"} for c in labels]}

    rows = {"a": row("g1", "train", ["caries", "caries"]),
            "b": row("g1", "train", ["caries", "plaque"]),
            "c": row("g2", "valid", ["plaque"])}
    stats = dashboard.stage_stats(rows, {"color": {"a", "b"}, "blur": {"b"}})
    assert stats["class_groups"]["caries"] == 1
    assert stats["class_groups"]["plaque"] == 2
    assert stats["flags"]["color"]["groups_all_flagged"] == 1
    assert stats["flags"]["blur"]["groups_all_flagged"] == 0
    assert stats["any_flag"] == 2
    rows["b"]["split"] = "test"
    with pytest.raises(ValueError, match="crosses splits"):
        dashboard.stage_stats(rows, {"color": {"a"}})


def test_duplicate_ids_and_checksum_changes(tmp_path):
    with pytest.raises(ValueError, match="Duplicate"):
        dashboard.index_rows([{"image_id": "a"}, {"image_id": "a"}])
    data = tmp_path / "data.jsonl"
    data.write_text("original\n", encoding="utf8")
    (tmp_path / "run.json").write_text(
        json.dumps({"outputs": {data.name: dashboard.digest(data)}}), encoding="utf8")
    dashboard.verify_run(tmp_path)
    data.write_text("changed\n", encoding="utf8")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        dashboard.verify_run(tmp_path)
