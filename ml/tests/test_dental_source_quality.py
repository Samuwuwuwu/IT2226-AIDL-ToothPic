import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts" / "dental"))
    return importlib.import_module("audit_dental_source_quality")


def test_source_comparison_uses_only_shared_bands(audit):
    rows = [{"source": s, "band": band, "strict": hit, "center": hit, "other_class": other}
            for s, band, hit, other in (("a", 0, True, ""), ("a", 0, False, "calculus"),
                                        ("a", 1, False, ""), ("a", 2, True, ""),
                                        ("b", 0, False, ""), ("b", 0, False, ""),
                                        ("b", 1, True, ""))]
    result = audit.source_comparison(rows, "a", minimum=1)
    assert result["shared_bands"] == 2
    assert result["source_in_shared_bands"] == 3
    assert result["adjusted_source_strict"] == pytest.approx(1 / 3)
    assert result["adjusted_other_strict"] == pytest.approx(1 / 3)
    cross = audit.source_comparison(rows, "a", minimum=1, overlap_target="calculus")
    assert cross["adjusted_source_overlap"] == pytest.approx(1 / 3)
    assert audit.source_comparison(rows, "a", minimum=5)["adjusted_source_strict"] is None
    assert audit.source_comparison(rows, "missing") is None


def test_cross_class_labels_count_pairs_and_photos_separately(audit):
    rows = [{"id": "photo", "class": c, "source": "source", "box": b}
            for c, b in (("calculus", [0, 0, .5, .5]),
                         ("tooth_discoloration", [0, 0, .5, .5]),
                         ("tooth_discoloration", [.1, .1, .2, .2]))]
    pair = audit.label_overlaps(rows)[0]
    assert pair["strict_pairs"] == pair["identical_pairs"] == 1
    assert pair["contained_pairs"] == 1
    assert pair["strict_photos"] == pair["contained_photos"] == 1


def test_reference_outcomes_preserve_cross_class_overlap(audit):
    refs = [{"target": "calculus", "box": [0, 0, .2, .2]}]
    predictions = [{"target": "tooth_discoloration", "box": [0, 0, .2, .2]}]
    result = audit.reference_outcomes(refs, predictions)[0]
    assert not result["strict"] and not result["center"]
    assert not result["class_in_photo"]
    assert result["other_class"] == "tooth_discoloration"


def test_paired_geometry_keeps_same_targets_and_excludes_pseudo_evidence(audit):
    source = {"source": "a", "target": "calculus", "box": [0, 0, .2, .2]}
    annotation = {"target": "calculus", "box": [0, 0, 1, 1], "merged_from": [source,
                  {**source, "source": "school", "kind": "pseudo"}]}
    results = audit.paired_geometry([annotation], [{"target": "calculus", "box": source["box"]}])
    assert set(results) == {("a", "calculus")}
    assert results["a", "calculus"]["targets"] == 1
    assert results["a", "calculus"]["source_only_strict"] == 1
    assert results["a", "calculus"]["merged_strict"] == 0


def test_pilot_checkpoint_checks_weights_and_manifest(audit, tmp_path):
    weights = tmp_path / "weights"
    weights.mkdir()
    checkpoint = weights / "best.pt"
    checkpoint.write_bytes(b"pilot")
    report = {"manifest_sha256": "manifest", "checkpoint_sha256": audit.sha(checkpoint)}
    (tmp_path / "focus_metrics.json").write_text(json.dumps(report), encoding="utf8")
    assert audit.pilot_checkpoint(tmp_path, "manifest")[0] == checkpoint
    with pytest.raises(ValueError):
        audit.pilot_checkpoint(tmp_path, "other")
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError):
        audit.pilot_checkpoint(tmp_path, "manifest")
