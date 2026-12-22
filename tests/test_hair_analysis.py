from types import SimpleNamespace

import numpy as np
import pytest

from training.hair_analysis import PortraitMatte, analysis_size, prepare_matte_tensor
from scripts.review_hair_analysis import hair_bounds


def test_analysis_dimensions_are_bounded_and_quantized_without_panorama_distortion():
    assert analysis_size((3909, 6253)) == (512, 800)
    assert analysis_size((100, 1000)) == (96, 1024)
    with pytest.raises(ValueError, match='Panoramic'):
        analysis_size((1, 1000))
    with pytest.raises(ValueError, match='Invalid'):
        analysis_size((0, 100))


def test_rgb16_analysis_matches_representable_rgb8_without_source_mutation():
    rgb8 = np.random.default_rng(42).integers(0, 256, (129, 193, 3), dtype=np.uint8)
    rgb16 = rgb8.astype(np.uint16) * 257
    original = rgb16.copy()
    expected, actual = prepare_matte_tensor(rgb8), prepare_matte_tensor(rgb16)
    np.testing.assert_array_equal(expected, actual)
    np.testing.assert_array_equal(rgb16, original)
    assert actual.dtype == np.float32 and actual.flags.c_contiguous and actual.min() >= -1 and actual.max() <= 1
    with pytest.raises(ValueError):
        prepare_matte_tensor(rgb8.astype(np.float32))


def test_matting_contract_rejects_bad_dimensions_and_nonfinite_output():
    model = object.__new__(PortraitMatte)
    output = np.full((1, 1, 64, 96), .5, np.float32)
    model.session = SimpleNamespace(run=lambda *args: [output])
    image = np.zeros((1, 3, 64, 96), np.float32)
    assert model.predict_tensor(image).shape == output.shape
    for bad in (image[:, :, :63], image.astype(np.float64), image + 2):
        with pytest.raises(ValueError, match='Expected'):
            model.predict_tensor(bad)
    output[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match='Invalid'):
        model.predict_tensor(image)


def test_matting_gpu_failure_retries_cpu_once_without_swallowing_cpu_error():
    model = object.__new__(PortraitMatte)
    calls = []
    def failed(*args):
        raise RuntimeError('simulated GPU failure')
    model.session = SimpleNamespace(run=failed, get_providers=lambda: ['DmlExecutionProvider', 'CPUExecutionProvider'])
    output = np.full((1, 1, 32, 32), .25, np.float32)
    def create(gpu):
        calls.append(gpu)
        return SimpleNamespace(run=lambda *args: [output], get_providers=lambda: ['CPUExecutionProvider'])
    model.create_session = create
    np.testing.assert_array_equal(model.predict_tensor(np.zeros((1, 3, 32, 32), np.float32)), output)
    assert calls == [False] and 'using CPU' in model.fallback
    model.session.run = failed
    with pytest.raises(RuntimeError):
        model.predict_tensor(np.zeros((1, 3, 32, 32), np.float32))


def test_head_crop_maps_neural_support_to_native_bounds_and_rejects_empty_support():
    probability = np.zeros((100, 200), np.float32)
    assert hair_bounds(probability, (1000, 2000)) is None
    probability[10:30, 80:120] = .8
    assert hair_bounds(probability, (1000, 2000)) == [640, 0, 1360, 460]
    assert hair_bounds(probability, (20, 40)) is None


def test_head_crop_excludes_background_false_hair_using_independent_person_alpha():
    probability = np.zeros((100, 200), np.float32)
    probability[10:30, 80:120] = .8
    probability[:5, :] = 1  # Large spurious background stripe.
    alpha = np.zeros_like(probability)
    alpha[10:30, 80:120] = 1
    assert hair_bounds(probability, (1000, 2000), alpha) == [640, 0, 1360, 460]
    assert hair_bounds(probability, (1000, 2000), np.zeros_like(alpha)) is None
