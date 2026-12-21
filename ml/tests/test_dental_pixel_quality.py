import sys
from pathlib import Path

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from audit_dental_pixel_quality import flags, grid_excess, measure, sheet_selections


def encoded(image):
    ok, raw = cv2.imencode(".png", image)
    assert ok
    return raw.tobytes()


def test_flat_and_saturated_images_are_measured_without_diagnosing():
    white = measure(encoded(np.full((128, 128, 3), 255, np.uint8)))
    assert white["white_fraction"] == 1
    assert white["gray_std"] == 0
    assert white["sharpness_laplacian"] == 0
    assert white["entropy_bits"] == 0
    assert {"overexposed", "near_uniform"} <= set(flags(white))

    red = np.zeros((128, 128, 3), np.uint8)
    red[:, :, 2] = 255
    result = measure(encoded(red))
    assert result["high_saturation_fraction"] == 1
    assert result["channel_clip_fraction"] == 1
    assert "high_saturation" in flags(result)


def test_grid_excess_detects_block_boundaries():
    gray = np.zeros((64, 64), np.uint8)
    gray[:, 8:16] = 40
    gray[:, 24:32] = 40
    assert grid_excess(gray) > grid_excess(np.zeros_like(gray))


def test_contact_selection_is_deterministic():
    metrics = measure(encoded(np.zeros((32, 32, 3), np.uint8)))
    rows = [{"sha256": str(i), "families": [str(i)], "sources": ["test"],
             "metrics": {**metrics, "min_side": i}} for i in range(30)]
    assert sheet_selections(rows, 3) == sheet_selections(list(reversed(rows)), 3)
