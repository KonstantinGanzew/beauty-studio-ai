import numpy as np
import pytest
import torch

from training.local_repair import observations
from training.repair_texture import internal_energy, tensor_observations, texture_energy_loss


def test_energy_matches_independent_rgb8_measurements_and_ignores_outside():
    rng = np.random.default_rng(42)
    rgb = rng.integers(30, 200, (32, 32, 3), dtype=np.uint8)
    holes = np.zeros((32, 32), bool)
    holes[8:24, 8:24] = True
    output = rgb.copy()
    output[holes] = np.rint(output[holes] * .8).astype(np.uint8)
    a, b = (torch.from_numpy(value.transpose(2, 0, 1)[None].copy()).float() / 255 for value in (rgb, output))
    mask = torch.from_numpy(holes[None, None].astype(np.float32))
    expected, measured = observations(rgb, output, holes), tensor_observations(a, b, mask)
    for key in measured:
        assert measured[key] == pytest.approx(expected[key], rel=1e-6, abs=1e-6)
    altered = b.clone()
    altered[..., :4, :4] = 100
    assert torch.equal(internal_energy(b, mask), internal_energy(altered, mask))


def test_energy_penalty_detects_flattening_and_has_finite_gradient():
    target = torch.full((1, 3, 32, 32), .5)
    target[..., ::2, :] = .6
    holes = torch.zeros(1, 1, 32, 32)
    holes[..., 8:24, 8:24] = 1
    restored = (target * .3).requires_grad_()
    loss = texture_energy_loss(restored, target, holes)
    assert loss > 0 and texture_energy_loss(target, target, holes) == 0
    loss.backward()
    assert torch.isfinite(restored.grad).all() and restored.grad.abs().sum() > 0


def test_empty_holes_and_flat_target_are_finite_without_texture():
    flat = torch.full((2, 3, 16, 16), .5)
    holes = torch.zeros(2, 1, 16, 16)
    assert texture_energy_loss(flat * .8, flat, holes) == 0
    holes[..., 4:12, 4:12] = 1
    assert texture_energy_loss(flat * .8, flat, holes) == 0
