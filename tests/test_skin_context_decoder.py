import pytest
import torch
from torch import nn

from training.skin_context_decoder import ContextDecoderTail, crop_features
from training.skin_transfer import DecoderTail


def test_context_tail_matches_full_output_and_weight_gradients():
    torch.manual_seed(12)
    parent = nn.Module()
    parent.dc_images_2 = nn.Conv2d(5, 2, 3, padding=1).double()
    parent.dc_images_1 = nn.Conv2d(5, 1, 1).double()
    full, cropped = DecoderTail(parent), ContextDecoderTail(parent)
    feature = torch.randn(1, 5, 30, 34, dtype=torch.float64)
    image = torch.randn(1, 3, 60, 68, dtype=torch.float64)
    expected = full(feature, image)[..., 20:40, 20:44]
    actual = cropped(feature[..., 9:21, 9:23], image[..., 20:40, 20:44])
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-12)
    actual.square().sum().backward()
    expected.square().sum().backward()
    for left, right in zip(full.parameters(), cropped.parameters()):
        torch.testing.assert_close(left.grad, right.grad, rtol=0, atol=1e-10)
    with pytest.raises(ValueError):
        cropped(feature[..., 10:20, 10:22], image[..., 20:40, 20:44])


def test_feature_halo_covers_the_central_receptive_field():
    feature = torch.arange(384 * 384).reshape(1, 1, 384, 384)
    actual = crop_features(feature)
    torch.testing.assert_close(actual, feature[..., 95:289, 95:289])
    assert actual.shape[-2:] == (194, 194)
    with pytest.raises(ValueError):
        crop_features(feature, halo=65)
