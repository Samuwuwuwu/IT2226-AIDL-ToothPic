import io
import sys
from pathlib import Path

import pytest

pytest.importorskip("cv2")
np = pytest.importorskip("numpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from PIL import Image
from audit_dental_augmentation_filter import category, decisions, final_decisions, warm_guard
from filter_dental_augmentations import aligned_colors, color_metrics
from fit_dental_color_forest import isolation_scores, percentiles


def color(sat=0., clip=0.):
    return {"high_saturation": sat, "chroma_clipped": clip, "mean_saturation": sat,
            "white_clipped": 0., "black_clipped": 0., "warm_clipped": clip}


def test_filters_only_extreme_or_aligned_color_outliers():
    metrics = {"normal": color(.15, .01), "fried": color(.55, .20),
               "colorful": color(.50, .005), "other": color(.12, .01)}
    pairs = [{"a": "fried", "b": "normal", "color_a": metrics["fried"],
              "color_b": metrics["normal"], "correlation": .98}]
    flags = decisions(metrics, pairs)
    assert set(flags) == {"fried"}
    assert len(flags["fried"]) == 2
    assert category("colorful", metrics, flags) == "unflagged_high"


def test_color_measurements_and_alignment_leave_source_pixels_unchanged():
    rng = np.random.default_rng(42)
    image = rng.integers(0, 256, (384, 384, 3), dtype=np.uint8)
    before = image.copy()
    raw = io.BytesIO()
    Image.fromarray(image).save(raw, format="PNG")
    proof = aligned_colors(raw.getvalue(), raw.getvalue())
    assert proof is not None and proof["correlation"] > .99
    assert proof["color_a"]["high_saturation"] == pytest.approx(proof["color_b"]["high_saturation"], abs=.01)
    assert np.array_equal(image, before)
    assert color_metrics(np.full((5, 5, 3), 255, np.uint8))["white_clipped"] == 1


def test_color_guard_and_forest_do_not_flag_blue_gloves_by_clipping_alone():
    assert not warm_guard({**color(.5, .1), "warm_clipped": .001})
    assert warm_guard(color(.5, .1))
    metrics = {"a": color(), "b": color()}
    flags = final_decisions(metrics, [], {"a": {"global_rank": .995}, "b": {"global_rank": .5}})
    assert set(flags) == {"a"}
    with pytest.raises(ValueError):
        final_decisions(metrics, [], {"a": {"global_rank": .995}})


def test_isolation_forest_is_reproducible_and_ranks_an_extreme_point():
    rng = np.random.default_rng(42)
    data = np.vstack([rng.normal(0, .1, (199, 3)), [8., 8., 8.]])
    scores = isolation_scores(data, trees=50, subsample=64)
    assert np.array_equal(scores, isolation_scores(data, trees=50, subsample=64))
    assert scores[-1] > np.quantile(scores[:-1], .95)
    assert percentiles(scores)[-1] > .99
