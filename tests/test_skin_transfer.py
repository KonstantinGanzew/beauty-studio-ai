import numpy as np
import pytest

torch = pytest.importorskip('torch')

from training.blemish_network import DetectionUNet  # noqa: E402 -- optional torch guard
from training.skin_transfer import DecoderTail, capture_input, frozen_digest, normalized, standardize, to_standardized, from_standardized  # noqa: E402
from training.train_partial_skin import balanced_loss  # noqa: E402


def test_standardization_preserves_logits_and_restores_classifier_with_constant_channel():
    torch.manual_seed(7)
    features = torch.randn(71, 67, dtype=torch.float64)
    features[:, 3] = 4.
    weight, bias = torch.randn(67, dtype=torch.float64), torch.tensor(.7, dtype=torch.float64)
    mean, scale = standardize(features)
    transformed_w, transformed_b = to_standardized(weight, bias, mean, scale)
    torch.testing.assert_close(features@weight+bias, ((features-mean)/scale)@transformed_w+transformed_b,
                               rtol=1e-12, atol=1e-12)
    restored_w, restored_b = from_standardized(transformed_w, transformed_b, mean, scale)
    torch.testing.assert_close(restored_w, weight, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(restored_b, bias, rtol=1e-12, atol=1e-12)
    assert scale[3] == 1e-6


def test_normalization_keeps_native_geometry_and_endpoint_range():
    rgb = np.zeros((64, 128, 3), np.uint8)
    rgb[3, 5, 2] = 255
    result = normalized(rgb, 'cpu')
    assert result.shape == (1, 3, 64, 128) and result[0, 2, 3, 5] == 1
    assert result[0, 0, 3, 5] == -1 and rgb[3, 5, 2] == 255


def test_spatial_decoder_reproduces_full_model_and_only_adapts_allowed_parameters():
    torch.manual_seed(42)
    model = DetectionUNet().eval().requires_grad_(False)
    allowed = ('dc_images_1.', 'dc_images_2.')
    before = frozen_digest(model, allowed)
    tail = DecoderTail(model)
    assert sum(p.numel() for p in tail.parameters()) == 110788
    image = torch.randn(1, 3, 64, 64)
    feature, baseline = capture_input(model, image, 'dc_images_2')
    torch.testing.assert_close(tail(feature, image), baseline, rtol=0, atol=0)
    assert not model.dc_images_2._forward_pre_hooks and not feature.requires_grad
    labels = torch.full((1, 1, 64, 64), 255, dtype=torch.uint8)
    labels[:, :, 10:14, 10:14] = 1
    labels[:, :, 40:48, 40:48] = 0
    optimizer = torch.optim.AdamW(tail.parameters(), lr=.001)
    loss = balanced_loss(tail(feature, image), labels)
    loss.backward()
    assert all(p.grad is None for p in model.parameters())
    assert tail.dc_images_2.conv.weight.grad.abs().sum() > 0
    optimizer.step()
    tail.install(model)
    assert frozen_digest(model, allowed) == before
    assert not any(module.training for module in model.modules())
    assert not torch.equal(model(image), baseline)
    torch.testing.assert_close(model(image), tail(feature, image), rtol=0, atol=0)


def test_frozen_digest_includes_batchnorm_buffers_even_in_adapted_block():
    model = DetectionUNet().eval()
    prefixes = ('dc_images_1.', 'dc_images_2.')
    before = frozen_digest(model, prefixes)
    with torch.no_grad():
        model.dc_images_2.bn.running_mean[0] += 1
    assert frozen_digest(model, prefixes) != before


def test_capture_removes_hook_when_forward_fails():
    model = DetectionUNet().eval()
    with pytest.raises(RuntimeError):
        capture_input(model, torch.zeros(1, 3, 65, 65), 'dc_images_2')
    assert not model.dc_images_2._forward_pre_hooks
