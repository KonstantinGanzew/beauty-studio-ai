import numpy as np
import pytest

from beautystudio.imaging import sample_max
from beautystudio.retouch_tiling import native_retouch


class ConstantCorrection:
    def __init__(self, levels=0):
        self.levels = levels
        self.calls = 0

    def predict_tile(self, tile):
        self.calls += 1
        return (tile.astype(np.float32)+self.levels)/sample_max(tile)


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_native_identity_keeps_every_bit_across_overlaps_and_image_borders(dtype):
    source = np.random.default_rng(42).integers(0, np.iinfo(dtype).max+1, (681, 899, 3), dtype=dtype)
    original = source.copy()
    result, effect, report = native_retouch(ConstantCorrection(), source, np.full(source.shape[:2], 255, np.uint8))
    np.testing.assert_array_equal(result, original)
    np.testing.assert_array_equal(effect, original)
    np.testing.assert_array_equal(source, original)
    assert report['tiles'] > 1 and report['overlap_pixels'] > 0
    assert report['overlap_max_weighted_std_rgb8'] == 0


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_native_constant_correction_has_no_tile_steps_and_mask_strength_are_applied_once(dtype):
    source = np.full((721, 913, 3), 1000 if dtype == np.uint16 else 100, dtype)
    mask = np.zeros(source.shape[:2], np.uint8)
    mask[10:700, 20:850] = 128
    mask[200:350, 200:350] = 0
    result, effect, report = native_retouch(ConstantCorrection(20), source, mask, .5)
    expected_effect = source.copy()
    expected_effect[mask > 0] += 20
    expected = source.copy()
    expected[mask > 0] += 5
    np.testing.assert_array_equal(effect, expected_effect)
    np.testing.assert_array_equal(result, expected)
    assert report['accumulator_pixels'] < mask.size


def test_empty_and_zero_strength_never_call_predictor():
    source = np.zeros((23, 45, 3), np.uint16)
    model = ConstantCorrection(20)
    for mask, strength in ((np.zeros(source.shape[:2], np.uint8), 1.), (np.full(source.shape[:2], 255, np.uint8), 0.)):
        result, effect, report = native_retouch(model, source, mask, strength)
        np.testing.assert_array_equal(result, source)
        np.testing.assert_array_equal(effect, source)
        assert report['tiles'] == 0
    assert model.calls == 0


def test_cancellation_between_tiles_leaves_input_untouched():
    source = np.full((600, 900, 3), 123, np.uint8)
    model = ConstantCorrection(20)
    def checkpoint():
        if model.calls == 1:
            raise InterruptedError('Cancelled by the caller.')
    with pytest.raises(InterruptedError):
        native_retouch(model, source, np.full(source.shape[:2], 255, np.uint8), checkpoint=checkpoint)
    assert model.calls == 1 and np.all(source == 123)


def test_native_rejects_nonfinite_prediction_and_invalid_strength():
    class Invalid:
        def predict_tile(self, tile):
            return np.full((512, 512, 3), np.nan, np.float32)
    source = np.zeros((32, 32, 3), np.uint8)
    mask = np.full((32, 32), 255, np.uint8)
    with pytest.raises(ValueError, match='invalid normalized'):
        native_retouch(Invalid(), source, mask)
    with pytest.raises(ValueError):
        native_retouch(ConstantCorrection(), source, mask, float('nan'))


def test_overlaps_reduce_an_artificial_predictor_border_jump():
    class Ramp:
        def predict_tile(self, tile):
            return tile.astype(np.float32)/255+np.linspace(-.04, .04, 512, dtype=np.float32)[None, :, None]
    source = np.full((400, 1400, 3), 128, np.uint8)
    result, _, report = native_retouch(Ramp(), source, np.full(source.shape[:2], 255, np.uint8))
    assert np.abs(np.diff(result.astype(np.int16), axis=1)).max() <= 1
    assert report['overlap_max_weighted_std_rgb8'] > 0
