import io
import sys
from pathlib import Path

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from audit_dental_dataset_health import box_metrics, image_metrics, padding


@pytest.mark.parametrize("color", [0, 255])
def test_detects_rotated_padding_and_leaves_unrotated_image_alone(color):
    content = np.full((180, 240, 3), (80, 120, 180), np.uint8)
    transform = cv2.getRotationMatrix2D((120, 90), 18, .8)
    rotated = cv2.warpAffine(content, transform, (240, 180), borderValue=(color,) * 3)
    lo, hi = rotated.min(axis=2), rotated.max(axis=2)
    mask = lo >= 238 if color == 255 else hi <= 16
    assert padding(mask)["rotated"]
    assert not padding(np.zeros((180, 240), dtype=bool))["rotated"]


def test_uniform_image_and_box_conflicts_are_separate_signals():
    ok, encoded = cv2.imencode(".png", np.full((120, 160, 3), 255, np.uint8))
    assert ok
    metrics = image_metrics(encoded.tobytes())
    assert metrics["center_std"] == 0
    assert not metrics["white_padding"]["rotated"]
    boxes = [{"target": "caries", "source": "a", "box": [.1, .1, .3, .3]},
             {"target": "calculus", "source": "b", "box": [.1, .1, .3, .3]}]
    assert box_metrics({"annotations": boxes})["cross_class_overlap"] == 1
