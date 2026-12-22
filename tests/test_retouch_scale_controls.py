import cv2
import numpy as np
import pytest

from training.retouch_scale_controls import gradient_error, scaled_spots


def test_scale_controls_use_same_centers_and_preserve_unallowed_pixels():
    target = np.full((600, 700, 3), [160, 125, 100], np.uint8)
    skin = np.zeros(target.shape[:2], bool)
    skin[40:-40, 40:-40] = True
    skin[250:300, 250:350] = False
    small, introduced_small, spots_small = scaled_spots(target, skin, 'bright_core', 1, 42)
    large, introduced_large, spots_large = scaled_spots(target, skin, 'bright_core', 3, 42)
    assert [row['center_xy'] for row in spots_small] == [row['center_xy'] for row in spots_large]
    np.testing.assert_allclose([row['radius']*3 for row in spots_small], [row['radius'] for row in spots_large])
    assert introduced_large.sum() > introduced_small.sum()*5
    for result, introduced in ((small, introduced_small), (large, introduced_large)):
        np.testing.assert_array_equal(result[~skin], target[~skin])
        assert cv2.connectedComponents(introduced.astype(np.uint8))[0]-1 == 6
    repeated, _, _ = scaled_spots(target, skin, 'bright_core', 3, 42)
    np.testing.assert_array_equal(repeated, large)
    assert np.all(target == [160, 125, 100])


def test_scale_controls_identity_and_insufficient_support():
    target = np.full((32, 32, 3), 100, np.uint8)
    result, introduced, spots = scaled_spots(target, np.ones((32, 32), bool), 'identity', 1, 42)
    np.testing.assert_array_equal(result, target)
    assert not introduced.any() and not spots
    with pytest.raises(ValueError, match='Insufficient'):
        scaled_spots(target, np.zeros((32, 32), bool), 'red_spots', 3, 42)


def test_gradient_error_ignores_outside_and_detects_changed_detail():
    target = np.full((8, 8, 3), 100, np.uint8)
    allowed = np.zeros((8, 8), bool)
    allowed[2:6, 2:6] = True
    result = target.copy()
    result[~allowed] = 255
    assert gradient_error(result, target, allowed) == 0
    result[3, 3] += 10
    assert gradient_error(result, target, allowed) > 0
