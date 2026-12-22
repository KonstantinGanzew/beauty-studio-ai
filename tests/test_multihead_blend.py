import numpy as np
import pytest

from training.multihead_blend import blend


def test_learned_soft_alpha_is_applied_once_with_exact_protection():
    source = np.full((2, 2, 3), 100, np.uint8)
    prediction = np.empty((2, 2, 6), np.float32)
    prediction[..., :3] = 200 / 255
    prediction[..., 3:] = [.1, .2, .4]
    support = np.array([[True, False], [True, True]])
    result, alpha = blend(source, prediction, support, .5)
    assert np.array_equal(result[support], np.full((3, 3), 120, np.uint8))
    assert np.array_equal(result[~support], source[~support])
    assert np.allclose(alpha[support], .2) and alpha[0, 1] == 0


def test_zero_strength_is_identity_even_when_raw_endpoint_changes_every_pixel():
    source = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    result, alpha = blend(source, np.ones((2, 2, 6), np.float32), np.ones((2, 2), bool), 0)
    assert np.array_equal(result, source) and not alpha.any()


def test_invalid_prediction_fails_before_composition():
    prediction = np.zeros((2, 2, 6), np.float32)
    prediction[0, 0, 3] = np.nan
    with pytest.raises(ValueError):
        blend(np.zeros((2, 2, 3), np.uint8), prediction, np.ones((2, 2), bool))
