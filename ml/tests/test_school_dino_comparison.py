import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from compare_school_dino import matches, nms, sample_manifest
from summarize_school_dino_geometry import contains_center


def test_sample_is_balanced_and_deterministic():
    rows = [{"original_label": c, "relative_path": f"{c}/{i}"} for c in ("a", "b") for i in range(8)]
    sample = sample_manifest(rows, 3, 42)
    assert sample == sample_manifest(list(reversed(rows)), 3, 42)
    assert len(sample) == 6


def test_matching_is_one_to_one_and_nms_removes_duplicates():
    box = {"box": [0, 0, 10, 10], "score": 0.8}
    assert matches([box, box], [box], 0.5) == 1
    assert len(nms([box, box])) == 1
    assert contains_center([0, 0, 20, 20], box["box"])
