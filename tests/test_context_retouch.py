import numpy as np
import pytest

from beautystudio.context_retouch import context_retouch
from beautystudio.imaging import sample_max


class Predictor:
    def __init__(self, correction=0):
        self.correction = correction
        self.calls = 0

    def predict_tile(self, image):
        self.calls += 1
        return (image.astype(np.float32)+self.correction)/sample_max(image)


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_context_identity_keeps_native_texture_and_low_bits(dtype):
    image = np.random.default_rng(42).integers(0, np.iinfo(dtype).max+1, (1107, 1269, 3), dtype=dtype)
    result, effect, report = context_retouch(Predictor(), image, np.full(image.shape[:2], 255, np.uint8))
    np.testing.assert_array_equal(result, image)
    np.testing.assert_array_equal(effect, image)
    assert report['model_calls'] == 1 and not report['source_rgb_resampled_for_output']


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_context_strength_and_soft_mask_applied_once_without_touching_protection(dtype):
    image = np.full((721, 917, 3), 100, dtype)
    mask = np.full(image.shape[:2], 128, np.uint8)
    mask[100:300, 200:400] = 0
    result, effect, _ = context_retouch(Predictor(20), image, mask, .5)
    expected = image.copy()
    expected[mask > 0] += 5
    np.testing.assert_array_equal(result, expected)
    assert np.all(effect[mask > 0] == 120) and np.all(effect[mask == 0] == 100)


def test_context_empty_mask_avoids_inference_and_cancellation_does_not_mutate_source():
    image = np.full((600, 700, 3), 100, np.uint8)
    predictor = Predictor(20)
    context_retouch(predictor, image, np.zeros(image.shape[:2], np.uint8))
    assert predictor.calls == 0
    def checkpoint():
        if predictor.calls:
            raise InterruptedError('Cancelled')
    with pytest.raises(InterruptedError):
        context_retouch(predictor, image, np.full(image.shape[:2], 255, np.uint8), checkpoint=checkpoint)
    assert np.all(image == 100)


def test_context_rejects_nonfinite_prediction():
    class Invalid(Predictor):
        def predict_tile(self, image):
            return np.full((512, 512, 3), np.nan, np.float32)
    with pytest.raises(ValueError, match='Invalid normalized'):
        context_retouch(Invalid(), np.zeros((600, 600, 3), np.uint8), np.full((600, 600), 255, np.uint8))
