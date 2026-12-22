import numpy as np
import pytest

from beautystudio.photometric import LUMA, linear_to_srgb, render_linear, render_u8, srgb_to_linear
from training.field_inference import measure_pair, predict_fields, task_features


def test_exposure_preserves_channel_ratios_and_avoids_clipped_highlights():
    source = np.random.default_rng(8).uniform(0, 1, (39, 43, 3)).astype(np.float32)
    source[0, :3] = [[1, .6, .2], [0, 0, 0], [.2, .4, .6]]
    fields = np.ones((39, 43, 1), dtype=np.float32)
    output = render_linear(source, fields, "dodge_burn")
    a = source / source.sum(axis=-1, keepdims=True).clip(1e-8)
    b = output / output.sum(axis=-1, keepdims=True).clip(1e-8)
    assert np.abs(a - b).max() < 2e-7
    assert output.max() < 1.000001 and output.min() >= 0
    assert np.allclose(output[0, 0], source[0, 0])
    assert np.array_equal(output[0, 1], source[0, 1])


def test_skin_tone_preserves_linear_luminance_including_gamut_boundary():
    rng = np.random.default_rng(9)
    source = rng.random((49, 37, 3), dtype=np.float32)
    source[0, :5] = [[1, 0, 0], [1, 1, 1], [0, 0, 0], [0, 0, 1], [0, 1, 0]]
    fields = rng.uniform(-1, 1, (49, 37, 2)).astype(np.float32)
    output = render_linear(source, fields, "skin_tone")
    assert np.abs(((output - source) * LUMA).sum(axis=-1)).max() < 3e-7
    assert output.min() >= 0 and output.max() <= 1
    assert np.array_equal(output[0, 2], [0, 0, 0])


@pytest.mark.parametrize("module,channels", [("skin_tone", 2), ("dodge_burn", 1)])
def test_identity_strength_protection_and_no_source_mutation(module, channels):
    rng = np.random.default_rng(10)
    source = rng.integers(0, 256, (33, 39, 3), dtype=np.uint8)
    original = source.copy()
    mask = rng.random(source.shape[:2]) > .3
    protected = rng.random(mask.shape) > .7
    fields = np.zeros((*mask.shape, channels), dtype=np.float32)
    assert np.array_equal(render_u8(source, fields, module, mask, protected), source)
    fields[:] = .1
    output = render_u8(source, fields, module, mask, protected)
    assert np.array_equal(output[~mask | protected], source[~mask | protected])
    assert np.array_equal(render_u8(source, fields, module, mask, protected, 0), source)
    assert np.array_equal(source, original)
    assert not np.array_equal(output, source)


def test_tiling_keeps_constant_fields_at_edges_overlap_and_padding():
    source = np.full((71, 133, 3), 128, dtype=np.uint8)
    editable = np.ones(source.shape[:2], dtype=bool)
    def predictor(inputs):
        assert inputs.shape == (1, 4, 64, 64)
        return np.full((1, 2, 8, 8), .125, dtype=np.float32)
    fields = predict_fields(predictor, source, editable, 64, "skin_tone", .15)
    assert fields.shape == (71, 133, 2)
    assert np.allclose(fields, .125, atol=1e-7)
    small = predict_fields(predictor, source[:17, :29], editable[:17, :29], 64, "skin_tone", .15)
    assert np.allclose(small, .125, atol=1e-7)
    assert np.isclose(srgb_to_linear(np.array([.5]))[0], .21404114)


@pytest.mark.parametrize("module,channels", [("skin_tone", 2), ("dodge_burn", 1)])
def test_row_bands_are_identical_to_full_frame_rendering(module, channels):
    rng = np.random.default_rng(99)
    source = rng.integers(0, 256, (777, 41, 3), dtype=np.uint8)
    fields = rng.uniform(-.1, .1, (777, 41, channels)).astype(np.float32)
    editable = np.ones(source.shape[:2], dtype=bool)
    protected = np.zeros_like(editable)
    expected = render_linear(srgb_to_linear(source / 255), fields, module)
    expected = np.round(np.clip(linear_to_srgb(expected), 0, 1) * 255).astype(np.uint8)
    actual = render_u8(source, fields, module, editable, protected)
    assert np.array_equal(actual, expected)


@pytest.mark.parametrize("module,channels", [("skin_tone", 2), ("dodge_burn", 1)])
def test_banded_metrics_equal_full_frame_reference(module, channels):
    rng = np.random.default_rng(100)
    source = rng.integers(30, 200, (603, 45, 3), dtype=np.uint8)
    target = source + np.uint8(3)
    fields = rng.uniform(-.1, .1, (603, 45, channels)).astype(np.float32)
    protected = rng.random(source.shape[:2]) > .8
    editable = ~protected
    editable[:256] = False
    metrics, prediction = measure_pair(source, target, editable, protected, fields, module, "correction")
    reference = task_features(srgb_to_linear(target / 255), module)
    before = np.abs(task_features(srgb_to_linear(source / 255), module) - reference)[editable]
    after = np.abs(task_features(srgb_to_linear(prediction / 255), module) - reference)[editable]
    assert metrics["target_error_before"] == pytest.approx(before.mean(dtype=np.float64), rel=1e-12)
    assert metrics["target_error_after"] == pytest.approx(after.mean(dtype=np.float64), rel=1e-12)
    assert metrics["feature_values"] == before.size
    assert metrics["outside_max_rgb_error"] == metrics["protected_max_rgb_error"] == 0
