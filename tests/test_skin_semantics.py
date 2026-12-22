import numpy as np
import pytest

from training.skin_semantics import native_crop, restrictions


def test_restrictions_preserve_detection_boundary_and_body():
    probability = np.array([[.49, .5, .9, .8]], np.float32)
    skin = np.array([[1, .55, .54, .9]], np.float32)
    body = np.array([[0, .6, .9, 0]], np.float32)
    face = np.array([[1, 0, .1, .7]], np.float32)
    hair = np.array([[0, .49, .1, .5]], np.float32)
    original = [array.copy() for array in (probability, skin, body, face, hair)]
    masks = restrictions(probability, skin, body, face, hair)
    assert masks['skin_hair'].tolist() == [[False, True, False, False]]
    assert masks['detail_hair'].tolist() == [[False, True, True, False]]
    for mask in masks.values():
        assert mask.dtype == bool and not (mask & ~masks['detector']).any()
    for before, after in zip(original, (probability, skin, body, face, hair)):
        np.testing.assert_array_equal(before, after)


def test_invalid_probabilities_are_rejected():
    valid = np.full((2, 3), .5, np.float32)
    for invalid in (valid[:1], valid.astype(np.uint8), np.full_like(valid, np.nan),
                    np.full_like(valid, np.inf), np.full_like(valid, -0.01), np.full_like(valid, 1.01)):
        with pytest.raises(ValueError):
            restrictions(valid, valid, valid, valid, invalid)


def test_native_crop_uses_xy_without_resampling_or_shared_storage():
    source = np.arange(6 * 7 * 3).reshape(6, 7, 3)
    crop = native_crop(source, [2, 1], 3)
    np.testing.assert_array_equal(crop, source[1:4, 2:5])
    crop[:] = 0
    assert source[1, 2, 0] != 0
    for origin, size in (([5, 1], 3), ([-1, 1], 1), ([1., 1], 1), ([1, 1], 0)):
        with pytest.raises(ValueError):
            native_crop(source, origin, size)
