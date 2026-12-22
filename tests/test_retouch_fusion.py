import numpy as np
import pytest

from beautystudio.retouch_fusion import fuse_corrections
from beautystudio.retouch_dominance import dominant_corrections


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_fusion_keeps_native_detail_when_context_correction_is_zero(dtype):
    source = np.full((800, 800, 3), 1000 if dtype == np.uint16 else 100, dtype)
    native = source.copy()
    native[::2] += 5
    native[1::2] -= 5
    mask = np.full(source.shape[:2], 255, np.uint8)
    result, effect, report = fuse_corrections(source, native, source, mask)
    np.testing.assert_array_equal(result, native)
    np.testing.assert_array_equal(effect, native)
    assert report['context_gate_pixels'] == 0


def test_fusion_replaces_constant_coarse_correction_and_applies_mask_once():
    source = np.full((800, 800, 3), 100, np.uint8)
    native, context = source+20, source+30
    mask = np.full(source.shape[:2], 128, np.uint8)
    mask[100:200, 200:300] = 0
    result, effect, _ = fuse_corrections(source, native, context, mask, .5)
    assert np.all(effect[mask > 0] == 130) and np.all(result[mask > 0] == 108)
    np.testing.assert_array_equal(result[mask == 0], source[mask == 0])


def test_fusion_rejects_nonfinite_or_reversed_gates():
    source = np.full((32, 32, 3), 100, np.uint8)
    mask = np.full((32, 32), 255, np.uint8)
    for low, high in ((4, 1), (float('nan'), 4)):
        with pytest.raises(ValueError):
            fuse_corrections(source, source, source, mask, gate_low=low, gate_high=high)


def test_dominance_does_not_replace_a_stronger_native_correction():
    source = np.full((800, 800, 3), 100, np.uint8)
    mask = np.full(source.shape[:2], 255, np.uint8)
    native, weaker_context = source+20, source+10
    result, _, report = dominant_corrections(source, native, weaker_context, mask)
    np.testing.assert_array_equal(result, native)
    assert report['context_gate_pixels'] == 0
    stronger, _, _ = dominant_corrections(source, native, source+30, mask)
    assert np.all(stronger == 130)
