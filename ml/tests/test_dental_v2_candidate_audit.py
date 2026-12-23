import sys
from pathlib import Path

import pytest

pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "dental"))

import audit_v2_candidates as audit


def test_strong_and_related_links_remain_distinct():
    rows = [
        {"id": "sonata/a", "source": "sonata", "source_labels": ["Caries"], "classes": ["caries"]},
        {"id": "oralscan/b", "source": "oralscan", "source_labels": ["Caries"], "classes": ["caries"]},
        {"id": "bmc/c", "source": "bmc", "source_labels": ["mask_1"], "classes": []},
    ]
    v1 = {"image": {"split": "test", "source_annotations": [{"target": "caries"}]}}
    links = [
        {"a": "sonata/a", "b": "v1/image", "strong": True},
        {"a": "oralscan/b", "b": "sonata/a", "strong": True},
        {"a": "bmc/c", "b": "sonata/a", "strong": False},
    ]
    report = audit.summarize(rows, v1, links)
    assert report["candidate_photo_groups"] == 2
    assert report["candidate_extra_images"] == 1
    assert rows[1]["v1_matches"] == [{"id": "image", "split": "test"}]
    assert rows[2]["v1_matches"] == []
    assert rows[2]["related_v1_splits"] == ["test"]
    assert rows[0]["split_group_id"] == rows[2]["split_group_id"]
    assert report["sources"]["bmc"]["images_with_related_v1"] == 1
    assert report["candidate_unlinked_group_class_images"] == {}
    assert report["candidate_images_linked_to_v1"] == 2


def test_existing_v1_split_groups_are_kept_for_related_photos():
    rows = [{"id": "sonata/a", "source": "sonata", "source_labels": ["Caries"],
             "classes": ["caries"]}]
    v1 = {name: {"split": "train", "split_group_id": "shared", "source_annotations": []}
          for name in ("first", "second")}
    audit.summarize(rows, v1, [{"a": "sonata/a", "b": "v1/first", "strong": False}])
    assert rows[0]["v1_matches"] == []
    assert rows[0]["related_v1_splits"] == ["train"]


def test_reports_cross_split_links_without_changing_v1():
    rows = [{"id": "sonata/a", "source": "sonata", "source_labels": ["Caries"],
             "classes": ["caries"]}]
    v1 = {"a": {"split": "train", "source_annotations": []},
          "b": {"split": "test", "source_annotations": []}}
    links = [{"a": "sonata/a", "b": "v1/a", "strong": True},
             {"a": "sonata/a", "b": "v1/b", "strong": True}]
    report = audit.summarize(rows, v1, links)
    assert report["strong_groups_with_v1_split_conflict"] == 1
    assert report["v1_images_in_strong_split_conflicts"] == 2
    assert rows[0]["related_v1_splits"] == ["test", "train"]
    assert v1["a"]["split"] == "train" and v1["b"]["split"] == "test"


def test_combined_scan_label_stays_combined():
    assert audit.SCAN_LABELS["Calculus-Plaque"] == "calculus_or_plaque"
    assert audit.SCAN_LABELS["Tooth Discoloration"] == "tooth_discoloration"
