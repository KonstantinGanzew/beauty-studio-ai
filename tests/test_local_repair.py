import numpy as np
import pytest
import torch

from training.local_repair import LocalRepairNet, observations, repair_loss
from training.repair_data import make_holes, sample_patch


def test_hidden_rgb_cannot_leak_into_prediction_and_outside_is_exact():
    torch.manual_seed(8)
    model = LocalRepairNet().eval()
    source = torch.rand(1, 3, 64, 64)
    holes = torch.zeros(1, 1, 64, 64)
    holes[..., 23:34, 29:40] = 1
    modified = source * (1 - holes) + torch.rand_like(source) * holes
    with torch.inference_mode():
        a, b = model(source, holes), model(modified, holes)
        identity = model(source, torch.zeros_like(holes))
    assert torch.equal(a, b) and torch.equal(identity, source)
    assert torch.equal(a * (1 - holes), source * (1 - holes))


def test_loss_supervises_only_missing_pixels_and_their_gradient_boundary():
    target = torch.rand(2, 3, 32, 32)
    holes = torch.zeros(2, 1, 32, 32)
    holes[..., 10:14, 10:14] = 1
    result = target.clone()
    result[..., :4, :4] = 0
    assert repair_loss(result, target, holes) == 0
    result[..., 10:14, 10:14] = 0
    assert repair_loss(result, target, holes) > 0


def test_native_masks_are_repeatable_and_never_cross_skin():
    skin = np.zeros((256, 256), bool)
    skin[30:230, 30:230] = True
    a, meta = make_holes(skin, np.random.default_rng(42), 12)
    b, repeated = make_holes(skin, np.random.default_rng(42), 12)
    assert np.array_equal(a, b) and meta == repeated and not np.any(a & ~skin)
    image = np.arange(256 * 256 * 3, dtype=np.uint32).reshape(256, 256, 3).astype(np.uint8)
    patch, holes = sample_patch(image, skin, np.random.default_rng(13))
    assert patch.shape == (128, 128, 3) and holes.any()
    # Rotation/cropping preserves the RGB triples of original pixels.
    assert set(map(tuple, patch.reshape(-1, 3))) <= set(map(tuple, image.reshape(-1, 3)))


def test_no_skin_cannot_create_supervision():
    with pytest.raises(ValueError):
        make_holes(np.zeros((64, 64), bool), np.random.default_rng(1))


def test_texture_energy_detects_flat_reconstruction_even_when_mean_is_correct():
    source = np.full((32, 32, 3), 100, np.uint8)
    source[::2] = 120
    holes = np.zeros((32, 32), bool)
    holes[8:24, 8:24] = True
    result = source.copy()
    result[holes] = 110
    metrics = observations(source, result, holes)
    assert metrics['gradient_energy_ratio'] == 0 and metrics['missing_mae_rgb8'] == 10
    assert metrics['outside_max_rgb8'] == 0
