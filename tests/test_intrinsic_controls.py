import numpy as np
import pytest

from training.intrinsic_controls import (
    control_field, intervene, linear_to_srgb, reconstruction_metrics,
    response_metrics, srgb_to_linear,
)


def test_srgb_transfer_preserves_16bit_samples():
    values = np.arange(65536, dtype=np.float32) / 65535
    result = linear_to_srgb(srgb_to_linear(values))
    assert np.array_equal(np.round(result * 65535).astype(np.uint16), np.arange(65536))


def test_controls_preserve_pixels_outside_skin_and_identity():
    mask = np.zeros((128, 128), bool)
    mask[20:115, 15:115] = True
    image = np.full((128, 128, 3), .45, np.float32)
    identity = intervene(image, control_field(mask, 'identity'))
    assert np.allclose(identity, image, atol=1e-7)
    for kind in ('neutral-shadow', 'red-chroma'):
        field = control_field(mask, kind)
        changed = intervene(image, field)
        assert np.all(field[~mask] == 0)
        assert np.allclose(changed[~mask], image[~mask], atol=1e-7)
        assert np.any(changed[mask] != image[mask])
    with pytest.raises(ValueError):
        control_field(np.zeros((128, 128), bool), 'neutral-shadow')


@pytest.mark.parametrize('kind,index', [('neutral-shadow', 1), ('red-chroma', 0)])
def test_response_separates_expected_component_from_cross_talk(kind, index):
    mask = np.ones((128, 128), bool)
    mask[[0, -1]] = False
    mask[:, [0, -1]] = False
    field = control_field(mask, kind)
    base = np.full((3, 128, 128, 3), .2, np.float32)
    correct = base.copy()
    correct[index] *= np.exp2(field)
    # A global scale ambiguity must not be mistaken for spatial cross-talk.
    correct[0] *= 1.1
    correct[1] *= .8
    result = response_metrics(base, correct, field, mask, kind)
    assert result['passes_diagnostic']
    assert result['target_relative_mae'] < 1e-4
    wrong = base.copy()
    wrong[1-index] *= np.exp2(field)
    result = response_metrics(base, wrong, field, mask, kind)
    assert not result['passes_diagnostic']
    assert result['target_relative_mae'] == pytest.approx(1, abs=1e-5)


def test_reconstruction_fits_only_nonnegative_global_scales():
    rng = np.random.default_rng(42)
    components = rng.uniform(.01, .3, (3, 16, 16, 3)).astype(np.float32)
    target = components[0] * components[1] * 1.7 + components[2] * .6
    metrics, fitted = reconstruction_metrics(linear_to_srgb(target), components)
    assert metrics['fitted_shading_scale'] == pytest.approx(1.7, abs=1e-5)
    assert metrics['fitted_residual_scale'] == pytest.approx(.6, abs=1e-5)
    assert metrics['fitted_linear_mae'] < 1e-7
    assert np.allclose(fitted, target, atol=1e-7)
    # This proves the scale-fitting calculation, not physical decomposition quality.


def test_adapter_keeps_rgb16_precision_and_rejects_oversized_analysis():
    from training.marigold_reference import MarigoldReference

    model = object.__new__(MarigoldReference)
    model.device = 'cpu'
    pixels = np.full((64, 64, 3), 32001, np.uint16)
    observed = []

    def forward(image, resolution, steps, seed):
        observed.append(image.copy())
        return np.stack([image, image, image])

    model._forward = forward
    prediction = model.predict(pixels, resolution=64)
    assert observed[0].dtype == np.float32
    assert observed[0][0, 0, 0] == pytest.approx(32001 / 65535, abs=1e-8)
    assert prediction.shape == (3, 64, 64, 3)
    with pytest.raises(ValueError):
        model.predict(pixels, resolution=1024)
