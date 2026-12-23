import io
import sys
from pathlib import Path

import pytest
import numpy as np
from PIL import Image

pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "dental"))

import audit_v2_candidates as audit
import plot_dental_canonical as plot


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


def test_bmc_masks_keep_distinct_source_codes_and_inferred_targets():
    mask = np.zeros((20, 20), dtype=np.uint8)
    for code in range(1, 5):
        mask[2:8, (code - 1) * 5:code * 5] = code
    stream = io.BytesIO()
    Image.fromarray(mask).save(stream, format="PNG")
    boxes = audit.bmc_annotations(stream.getvalue(), "example.png")
    assert {b["original_label"]: b["target"] for b in boxes} == audit.BMC_LABELS
    assert all(b["mapping"] == "inferred_spatial_agreement" for b in boxes)


def test_bmc_rejects_unknown_mask_values():
    stream = io.BytesIO()
    Image.fromarray(np.full((10, 10), 5, dtype=np.uint8)).save(stream, format="PNG")
    with pytest.raises(ValueError, match="Unexpected BMC mask values"):
        audit.bmc_annotations(stream.getvalue(), "example.png")


def test_family_balance_excludes_v1_and_counts_each_new_family_once():
    v1 = [{"status": "accepted", "photo_family_id": "old", "annotations": [{"target": "caries"}]}]
    candidates = [
        {"photo_family_id": "linked", "v1_matches": [{"id": "old"}], "related_v1_splits": ["train"],
         "source": "sonata", "classes": ["caries"], "source_labels": ["Caries"]},
        {"photo_family_id": "related", "v1_matches": [], "related_v1_splits": ["test"],
         "source": "sonata", "classes": ["caries"], "source_labels": ["Caries"]},
        {"photo_family_id": "new", "v1_matches": [], "related_v1_splits": [],
         "source": "sonata", "classes": ["calculus"], "source_labels": ["Calculus"]},
        {"photo_family_id": "new", "v1_matches": [], "related_v1_splits": [],
         "source": "oralscan", "classes": ["calculus_or_plaque"], "source_labels": ["Calculus-Plaque"]},
    ]
    report = plot.family_balance(v1, candidates)
    assert report["v1_families"] == 1
    assert report["v2_unlinked_families"] == 1
    assert report["excluded_related_only_families"] == 1
    assert report["v2_class_families"]["any_calculus_or_plaque"] == 1
    assert report["v2_class_families"].get("plaque", 0) == 0
    assert report["v2_sources"]["sonata"]["families"] == 1
