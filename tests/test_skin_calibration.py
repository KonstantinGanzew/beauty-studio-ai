import numpy as np
import pytest

from training.skin_calibration import calibrate, decisions, spatial_view, summarize


def test_tied_negatives_meet_both_budgets_at_smallest_float32_threshold():
    first = np.array([[.9, .8, .8, .1], [.7, .4, .2, .1]], np.float32)
    second = np.array([[.95, .6, .2, .1], [.8, .5, .3, .1]], np.float32)
    labels = np.zeros((2, 4), np.uint8)
    threshold = calibrate([(first, labels), (second, labels)], pooled_max=.25, each_max=.25)
    assert threshold == float(np.nextafter(np.float32(.8), np.float32(np.inf)))
    assert decisions(first, threshold).sum() == decisions(second, threshold).sum() == 1
    lower = np.nextafter(np.float32(threshold), np.float32(-np.inf))
    assert decisions(first, lower).sum() == 3  # This violates the per-case 2-pixel budget.


def test_unknown_and_candidate_probabilities_do_not_choose_operating_threshold():
    labels = np.array([[0, 0, 1], [1, 255, 255]], np.uint8)
    probability = np.array([[.2, .4, .7], [.8, .9, .1]], np.float32)
    expected = calibrate([(probability, labels)], pooled_max=0, each_max=0)
    changed = probability.copy()
    changed[labels != 0] = 0
    assert calibrate([(changed, labels)], pooled_max=0, each_max=0) == expected
    result = summarize(probability, labels, expected)
    assert result['candidate_pixels'] == result['retained_pixels'] == result['unknown_pixels'] == 2
    assert result['true_positive'] == 2 and result['false_positive'] == 0
    assert result['unknown_prediction_fraction'] == .5


def test_saturated_negatives_abstain_and_invalid_calibration_is_rejected():
    probability = np.ones((2, 2), np.float32)
    labels = np.zeros((2, 2), np.uint8)
    assert calibrate([(probability, labels)]) is None
    assert not decisions(probability, None).any()
    assert calibrate([(probability, labels)], 1, 1) == 0
    for rows in ([], [(probability, labels + 1)], [(probability * np.nan, labels)]):
        with pytest.raises(ValueError):
            calibrate(rows)
    with pytest.raises(ValueError):
        calibrate([(probability, labels)], pooled_max=float('nan'))


def test_geometric_inverse_restores_native_coordinates_for_images_and_maps():
    image = np.arange(7 * 7 * 3, dtype=np.uint8).reshape(7, 7, 3)
    for value in (image, image[..., 0]):
        for name in ('identity', 'flip_horizontal', 'rotate90'):
            transformed = spatial_view(value, name)
            assert not np.shares_memory(value, transformed)
            np.testing.assert_array_equal(spatial_view(transformed, name, inverse=True), value)
    with pytest.raises(ValueError):
        spatial_view(image[:3], 'rotate90')
