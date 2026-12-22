import numpy as np
import pytest

from training.multihead_metrics import aggregate_localization, localization


def test_unknown_predictions_do_not_become_false_positives():
    probability = np.array([[.9, .1], [.8, .7]], np.float32)
    labels = np.array([[1, 0], [255, 255]], np.uint8)
    result = aggregate_localization([localization(probability, labels)])
    assert result["groups"]["candidate"]["selected_fraction"] == 1
    assert result["groups"]["retain"]["selected_fraction"] == 0
    assert result["groups"]["unknown"]["selected_fraction"] == 1
    assert result["localization_gate_passed"] and not result["restoration_quality_established"]


def test_empty_candidate_class_and_worst_image_cannot_pass_silently():
    labels = np.zeros((2, 2), np.uint8)
    empty = localization(np.zeros((2, 2), np.float32), labels)
    assert not aggregate_localization([empty])["localization_gate_passed"]
    a = localization(np.array([[.9, .9]], np.float32), np.array([[1, 0]], np.uint8))
    b = localization(np.zeros((10, 10), np.float32), np.zeros((10, 10), np.uint8))
    result = aggregate_localization([a, b])
    assert result["groups"]["retain"]["selected_fraction"] == pytest.approx(1 / 101)
    assert result["worst_retained_selected_fraction"] == 1
    assert not result["localization_gate_passed"]


def test_nonfinite_mask_is_rejected_before_metrics():
    with pytest.raises(ValueError):
        localization(np.array([[np.nan]], np.float32), np.array([[1]], np.uint8))
