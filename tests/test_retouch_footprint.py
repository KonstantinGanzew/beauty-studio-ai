import numpy as np
import pytest

from training.retouch_footprint import aggregate, footprint, native_window


@pytest.mark.parametrize("size", [384, 1024])
def test_native_context_keeps_original_coordinates_and_pads_masks_with_zero(size):
    rgb = np.arange(600 * 700 * 3, dtype=np.uint32).reshape(600, 700, 3)
    origin = (-113, -73)
    window = native_window(rgb, origin, size, reflect=True)
    mask = native_window(np.ones((600, 700), np.float32), origin, size)
    for y, x in ((0, 0), (80, 120), (200, 200)):
        assert np.array_equal(window[y + 73, x + 113], rgb[y, x])
        assert mask[y + 73, x + 113] == 1
    assert not mask[:73].any() and not mask[:, :113].any()


def test_larger_context_has_exact_same_central_native_crop():
    rgb = np.random.default_rng(42).integers(0, 256, (800, 900, 3), dtype=np.uint8)
    small = native_window(rgb, (190, 160), 384, True)
    large = native_window(rgb, (-130, -160), 1024, True)
    assert np.array_equal(large[320:704, 320:704], small)


def test_unknown_changes_do_not_count_as_retained_errors_or_candidate_coverage():
    source = np.zeros((2, 2, 3), np.uint8)
    result = np.full_like(source, 200)
    labels = np.array([[1, 0], [255, 255]], np.uint8)
    result[0, 0] = 3
    result[0, 1] = 0
    row = footprint(source, result, labels, np.ones((2, 2), bool))
    summary = aggregate([row])
    assert summary["groups"]["candidate"]["changed_fraction"] == 1
    assert summary["groups"]["retain"]["changed_fraction"] == 0
    assert summary["groups"]["unknown"]["changed_fraction"] == 1
    assert summary["footprint_gate_passed"] and not summary["restoration_quality_established"]


def test_missing_candidate_class_cannot_pass_by_preserving_everything():
    source = np.zeros((2, 2, 3), np.uint8)
    labels = np.zeros((2, 2), np.uint8)
    result = aggregate([footprint(source, source, labels, np.zeros((2, 2), bool))])
    assert result["groups"]["candidate"]["changed_fraction"] is None
    assert not result["footprint_gate_passed"]


def test_changed_protected_pixel_is_a_failure_even_with_good_sparse_counts():
    source = np.zeros((2, 2, 3), np.uint8)
    result = source.copy()
    result[0, 0] = 5
    result[1, 1] = 1
    labels = np.array([[1, 0], [255, 255]], np.uint8)
    support = np.array([[True, True], [False, False]])
    summary = aggregate([footprint(source, result, labels, support)])
    assert summary["outside_support_max_rgb8"] == 1
    assert not summary["footprint_gate_passed"]
