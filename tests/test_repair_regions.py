import numpy as np
import pytest

from training.repair_regions import repair_regions


def test_border_reflection_cannot_leak_hidden_pixels_and_protection_is_exact():
    source = np.random.default_rng(42).integers(0, 256, (128, 128, 3), dtype=np.uint8)
    holes = np.zeros((128, 128), bool)
    holes[1:8, 1:8] = True
    altered = source.copy()
    altered[holes] = 255 - altered[holes]
    feeds = []
    def predictor(rgb, mask):
        feeds.append((rgb.copy(), mask.copy()))
        return np.full_like(rgb, .5)
    a, b = repair_regions(source, holes, predictor), repair_regions(altered, holes, predictor)
    assert np.array_equal(feeds[0][0], feeds[1][0]) and np.array_equal(feeds[0][1], feeds[1][1])
    assert np.array_equal(a, b) and np.all(a[holes] == .5)
    assert np.array_equal(np.rint(a[~holes] * 255).astype(np.uint8), source[~holes])


def test_empty_mask_preserves_source_without_model_execution():
    source = np.full((64, 64, 3), 91, np.uint8)
    def unexpected(rgb, mask):
        raise AssertionError("No model call expected")
    result = repair_regions(source, np.zeros((64, 64), bool), unexpected)
    assert np.array_equal(np.rint(result * 255).astype(np.uint8), source)


def test_large_component_fails_before_network_execution():
    with pytest.raises(ValueError):
        repair_regions(np.zeros((128, 128, 3), np.uint8), np.ones((128, 128), bool), None)
