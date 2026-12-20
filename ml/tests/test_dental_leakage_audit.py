import importlib.util
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

spec = importlib.util.spec_from_file_location(
    "dental_leakage_audit", Path(__file__).resolve().parents[2] / "scripts/audit_dental_split_leakage.py"
)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_geometric_verification_accepts_a_rotated_copy_and_rejects_noise(tmp_path):
    cv2.setNumThreads(1)
    rng = np.random.default_rng(42)
    texture = rng.integers(0, 256, (400, 400), dtype=np.uint8)
    original = cv2.normalize(cv2.GaussianBlur(texture, (7, 7), 1.5), None, 0, 255, cv2.NORM_MINMAX)
    path = tmp_path / "reference.png"
    cv2.imwrite(str(path), original)
    points_b, desc_b = audit.describe(original)
    matrix = cv2.getRotationMatrix2D((200, 200), 20, 1)
    rotated = cv2.warpAffine(original, matrix, (400, 400), borderMode=cv2.BORDER_REFLECT_101)
    points_a, desc_a = audit.describe(rotated)
    assert audit.verify(points_a, desc_a, rotated, points_b, desc_b, original.shape, path)
    noise = rng.integers(0, 256, (400, 400), dtype=np.uint8)
    points_a, desc_a = audit.describe(noise)
    assert audit.verify(points_a, desc_a, noise, points_b, desc_b, original.shape, path) is None


def test_summary_counts_unique_queries_and_train_connections():
    def pair(a, b, splits, corr):
        return {"query": a, "reference": b, "splits": splits, "sources": [["s"], ["s"]],
                "correlation": corr, "inliers": 40, "inlier_fraction": .7}

    report = {"queries": 3, "limitations": "Candidates", "pairs": [
        pair("v", "t", ["valid", "train"], .99), pair("x", "v", ["test", "valid"], .98),
        pair("x", "t", ["test", "train"], .8)]}
    result = audit.summarize_pairs(report)["high_agreement_candidates"]
    assert result["pairs"] == 2
    assert result["unique_queries"] == 2
    assert result["direct_train_linked_queries"] == {"valid": 1}
    assert result["queries_connected_to_train"] == 2


def test_hash_lookup_prefers_the_original_descriptor():
    rng = np.random.default_rng(42)
    desc = rng.integers(0, 256, (30, 32), dtype=np.uint8)
    cache = {"descriptors": desc, "offsets": np.array([0, 10, 20, 30])}
    bits, tables = audit.build_tables(cache)
    votes = audit.votes_for(desc[10:20], bits, tables, 3)
    assert votes.argmax() == 1
