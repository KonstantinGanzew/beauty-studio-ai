import numpy as np
import pytest

from training.pixelmaster_candidate import compose


@pytest.mark.parametrize("dtype,maximum", [(np.uint8, 255), (np.uint16, 65535)])
def test_endpoint_strength_and_protection_are_exact(dtype, maximum):
    source = np.full((2, 3, 3), maximum // 3, dtype)
    endpoint = np.full(source.shape, .8, np.float32)
    support = np.array([[True, False, True], [False, True, False]])
    zero = compose(source, endpoint, support, 0)
    half = compose(source, endpoint, support, .5)
    full = compose(source, endpoint, support, 1)
    assert np.array_equal(zero, source)
    assert np.array_equal(full[~support], source[~support])
    assert np.array_equal(half[~support], source[~support])
    assert np.max(np.abs(2 * half[support].astype(np.int32) - source[support].astype(np.int32) - full[support])) <= 1
    assert np.all(full[support] == round(float(np.float32(.8)) * maximum))


@pytest.mark.parametrize("strength", [-.1, 1.1, float("nan"), float("inf")])
def test_invalid_strength_never_changes_input(strength):
    source = np.full((2, 2, 3), 123, np.uint8)
    with pytest.raises(ValueError):
        compose(source, source.astype(np.float32) / 255, np.ones((2, 2), bool), strength)
    assert np.all(source == 123)
