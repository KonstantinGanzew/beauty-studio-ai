"""Preservation and classifier-free batch contracts of the research adapter."""
import numpy as np
import pytest
import torch

from training.iclight_reference import append_condition, foreground_on_gray


def test_gray_foreground_preserves_opaque_pixels_and_neutralizes_background():
    rgb = np.array([[[0, 128, 255], [42, 87, 190], [0, 100, 255]]], dtype=np.uint8)
    alpha = np.array([[1.0, 0.0, 0.5]], dtype=np.float32)
    before = rgb.copy()
    output = foreground_on_gray(rgb, alpha)
    np.testing.assert_array_equal(output[0, 0], rgb[0, 0])
    np.testing.assert_array_equal(output[0, 1], [127, 127, 127])
    np.testing.assert_array_equal(output[0, 2], [63, 113, 191])
    np.testing.assert_array_equal(rgb, before)
    for invalid in (np.array([[np.nan, 0, 1]]), np.array([[0, -0.1, 1]]), np.zeros((2, 3))):
        with pytest.raises(ValueError):
            foreground_on_gray(rgb, invalid)


def test_condition_repeats_sample_order_for_classifier_free_guidance():
    sample = torch.zeros(4, 4, 2, 3, dtype=torch.float64)
    condition = torch.stack((torch.ones(4, 2, 3), torch.full((4, 2, 3), 2)))
    output = append_condition(sample, condition)
    assert output.shape == (4, 8, 2, 3)
    assert output.dtype == sample.dtype
    torch.testing.assert_close(output[:, :4], sample)
    torch.testing.assert_close(output[:, 4:, 0, 0], torch.tensor([[1]*4, [2]*4, [1]*4, [2]*4], dtype=sample.dtype))
    torch.testing.assert_close(condition[0], torch.ones(4, 2, 3))


def test_condition_rejects_misaligned_latents():
    sample = torch.zeros(2, 4, 3, 5)
    for condition in (torch.zeros(3, 4, 3, 5), torch.zeros(1, 4, 3, 6),
                      torch.zeros(1, 8, 3, 5), torch.zeros(0, 4, 3, 5)):
        with pytest.raises(ValueError):
            append_condition(sample, condition)
