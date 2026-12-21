import sys
from pathlib import Path

import pytest

pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from match_dental_photo_families import components, completed_prefix
from screen_dental_photo_families import eligible, local_endpoint, ordered_images
from screen_dental_binary import partition_sources


def test_components_keep_only_strong_links_and_follow_chains():
    rows = [{"id": name} for name in "abcd"]

    def pair(a, b, correlation):
        return {"query": a, "reference": b, "correlation": correlation,
                "inliers": 40, "inlier_fraction": .6}

    groups = components(rows, [pair("a", "b", .97), pair("b", "c", .96), pair("c", "d", .8)])
    assert [[r["id"] for r in group] for group in groups] == [["a", "b", "c"], ["d"]]


def test_result_prefix_recovers_only_incomplete_last_line(tmp_path):
    results = tmp_path / "queries.jsonl"
    results.write_bytes(b'{"id":"a"}\n{"id":')
    assert completed_prefix(results, [{"id": "a"}, {"id": "b"}]) == 1
    assert results.read_bytes() == b'{"id":"a"}\n'
    with pytest.raises(ValueError):
        completed_prefix(results, [{"id": "wrong"}])


def test_screening_requires_individual_clear_result_and_complete_families():
    assert eligible({"status": "usable", "issues": []})
    assert not eligible({"status": "usable", "issues": ["render"]})
    assert not eligible({"status": "uncertain", "issues": []})
    rows = [{"id": "a"}, {"id": "b"}]
    families = [{"family_id": "f", "members": ["b", "a"]}]
    assert [r["id"] for r in ordered_images(rows, families)] == ["a", "b"]
    with pytest.raises(ValueError):
        ordered_images(rows, [{"family_id": "f", "members": ["a", "a"]}])


def test_qwen_endpoint_stays_local():
    assert local_endpoint("http://127.0.0.1:11436") == "http://127.0.0.1:11436"
    for endpoint in ("https://example.com", "http://example.com:11436", "http://127.0.0.1:11436/api"):
        with pytest.raises(ValueError):
            local_endpoint(endpoint)


def test_source_exclusion_preserves_mixed_provenance():
    rows = [{"id": "a", "sources": ["hibogi", "school"]},
            {"id": "b", "sources": ["school"]}, {"id": "c", "sources": ["hibogi"]}]
    kept, skipped = partition_sources(rows, ["hibogi"])
    assert [r["id"] for r in kept] == ["b"]
    assert [r["id"] for r in skipped] == ["a", "c"]
    assert skipped[0]["sources"] == ["hibogi", "school"]
    with pytest.raises(ValueError):
        partition_sources(rows, ["unknown"])
