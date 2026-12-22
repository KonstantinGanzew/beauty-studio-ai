from types import SimpleNamespace

import numpy as np
import pytest

from beautystudio.imaging import composite
from training.trimap_matting import TrimapMatte, compositing_selection, make_trimap, peripheral_proposals, prepare_tensor, refine_native


def test_native_preprocessing_preserves_odd_pixel_geometry_and_rgb16_equivalence():
    rgb = np.random.default_rng(42).integers(0, 256, (47, 63, 3), dtype=np.uint8)
    trimap = np.full((47, 63), 128, np.uint8)
    trimap[0], trimap[-1] = 0, 255
    native16 = rgb.astype(np.uint16) * 257
    before = native16.copy()
    tensor = prepare_tensor(native16, trimap)
    assert tensor.shape == (1, 4, 64, 64)
    expected_rgb = (rgb.transpose(2, 0, 1).astype(np.float32) / np.float32(255) - np.float32(.5)) / np.float32(.5)
    np.testing.assert_array_equal(tensor[0, :3, :47, :63], expected_rgb)
    np.testing.assert_array_equal(tensor[0, 3, :47, :63], trimap.astype(np.float32) / np.float32(255))
    assert not tensor[:, :, 47:].any() and not tensor[:, :, :, 63:].any()
    np.testing.assert_array_equal(tensor, prepare_tensor(rgb, trimap))
    np.testing.assert_array_equal(native16, before)
    with pytest.raises(ValueError, match='trimap'):
        prepare_tensor(rgb, np.full((47, 63), 127, np.uint8))


def test_coarse_trimap_keeps_ambiguity_and_requires_both_reliable_classes():
    alpha = np.zeros((128, 128), np.float32)
    alpha[32:96, 32:96] = 1
    trimap = make_trimap(alpha, radius=8)
    assert trimap[0, 0] == 0 and trimap[64, 64] == 255
    assert np.all(trimap[28:38, 64] == 128)
    with pytest.raises(ValueError, match='reliable'):
        make_trimap(np.full((128, 128), .5, np.float32))


def test_native_stitching_preserves_pixel_ramp_known_regions_and_cancellation():
    rgb = np.zeros((403, 529, 3), np.uint8)
    rgb[:, :, 0] = np.arange(529, dtype=np.uint16) % 256
    trimap = np.full(rgb.shape[:2], 128, np.uint8)
    trimap[:10], trimap[-10:] = 0, 255
    model = SimpleNamespace(predict=lambda image, hint: image[:, :, 0].astype(np.float32) / 255)
    result, report = refine_native(model, rgb, trimap, tile=256, overlap=64)
    np.testing.assert_allclose(result[10:-10], rgb[10:-10, :, 0] / 255, atol=2e-7)
    assert not result[:10].any() and np.all(result[-10:] == 1) and report['tiles'] > 1
    calls = []
    def cancelled():
        calls.append(True)
        if len(calls) == 2:
            raise RuntimeError('cancelled')
    with pytest.raises(RuntimeError, match='cancelled'):
        refine_native(model, rgb, trimap, tile=256, overlap=64, checkpoint=cancelled)


def test_known_only_trimap_skips_inference_and_bad_probabilities_fail():
    rgb = np.zeros((63, 71, 3), np.uint8)
    trimap = np.zeros(rgb.shape[:2], np.uint8)
    trimap[:, 30:] = 255
    model = SimpleNamespace(predict=lambda *args: pytest.fail('Known regions must not run a model.'))
    result, report = refine_native(model, rgb, trimap, tile=256, overlap=64)
    np.testing.assert_array_equal(result, trimap.astype(np.float32) / 255)
    assert report['tiles'] == 0
    model.predict = lambda *args: np.full(trimap.shape, np.nan, np.float32)
    with pytest.raises(ValueError, match='Invalid native'):
        refine_native(model, rgb, np.full_like(trimap, 128), tile=256, overlap=64)


def test_trimap_gpu_failure_retries_cpu_once_and_validates_four_channel_input():
    model = object.__new__(TrimapMatte)
    def failure(*args):
        raise RuntimeError('simulated GPU failure')
    model.session = SimpleNamespace(run=failure, get_providers=lambda: ['DmlExecutionProvider'])
    output = np.full((1, 1, 32, 32), .25, np.float32)
    calls = []
    def create(gpu):
        calls.append(gpu)
        return SimpleNamespace(run=lambda *args: [output], get_providers=lambda: ['CPUExecutionProvider'])
    model.create_session = create
    tensor = np.zeros((1, 4, 32, 32), np.float32)
    np.testing.assert_array_equal(model.predict_tensor(tensor), output)
    assert calls == [False]
    tensor[:, 3] = .25
    with pytest.raises(ValueError, match='Expected'):
        model.predict_tensor(tensor)
    tensor[:, 3] = 0
    output[0, 0, 0, 0] = np.inf
    with pytest.raises(ValueError, match='Invalid'):
        model.predict_tensor(tensor)
    model.session.run = failure
    with pytest.raises(RuntimeError):
        model.predict_tensor(tensor)


def test_peripheral_proposals_require_hair_evidence_and_preserve_thick_core_and_known_regions():
    alpha = np.zeros((256, 256), np.float32)
    alpha[80:220, 100:200] = 1
    alpha[130:132, 50:110] = .7
    trimap = np.full(alpha.shape, 128, np.uint8)
    trimap[:, :52] = 0
    hair = np.ones_like(alpha)
    mask, report = peripheral_proposals(alpha, hair, trimap)
    assert mask.any() and report['components'] == 1
    assert not mask[:, :52].any() and not mask[80:220, 100:200].any()
    assert report['review_required'] and not report['learned_stray_hair_classifier']
    no_evidence, _ = peripheral_proposals(alpha, np.zeros_like(hair), trimap)
    assert not no_evidence.any()


def test_reconstruction_context_is_not_automatically_applied_to_the_background_rgb16():
    original = np.full((32, 32, 3), 43210, np.uint16)
    model_output = np.full_like(original, 1000)
    repair = np.full((32, 32), 255, np.uint8)
    alpha = np.zeros(repair.shape, np.float32)
    alpha[:, 12:14] = .8
    alpha[:, 14] = .01
    selection = compositing_selection(alpha, repair)
    result = composite(original, model_output, selection, 1)
    assert np.all(result[:, 12:14] == 1000)
    np.testing.assert_array_equal(result[selection == 0], original[selection == 0])
    repair[:, 13] = 0
    assert not compositing_selection(alpha, repair)[:, 13].any()
