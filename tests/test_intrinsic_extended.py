import numpy as np
import pytest

from beautystudio.photometric import srgb_to_linear
from training.intrinsic_extended import learning_rate, preferable, selection_metrics


def test_rgb_selection_requires_preservation_and_earliest_ties():
    original = {'preservation_passed': True, 'correction_mean_after_rgb8': 1.}
    assert preferable(original, None)
    assert not preferable({'preservation_passed': False, 'correction_mean_after_rgb8': 0.}, original)
    assert not preferable(original.copy(), original)
    assert not preferable({'preservation_passed': True, 'correction_mean_after_rgb8': 1.1}, original)
    assert preferable({'preservation_passed': True, 'correction_mean_after_rgb8': .5}, original)


def test_annealed_schedule_has_exact_endpoints_and_valid_steps():
    settings = {'steps': 30000, 'warmup_steps': 500, 'learning_rate': .001, 'minimum_learning_rate': .00001}
    values = np.array([learning_rate(step, settings) for step in range(1, 30001)])
    assert values[0] == pytest.approx(.001/500)
    assert values[499] == .001 and values[-1] == .00001
    assert (np.diff(values[:500]) > 0).all() and (np.diff(values[499:]) < 0).all()
    for step in (0, 30001):
        with pytest.raises(ValueError):
            learning_rate(step, settings)


def test_rgb_selection_matches_known_exposure_and_identity_constraints():
    source = np.full((96, 96, 3), 120, np.uint8)
    editable = np.zeros((96, 96), bool)
    editable[8:88, 8:88] = True
    target = source.copy()
    target[editable] = 135
    pixels = {0: (source, target, editable, ~editable), 1: (source, source, editable, ~editable)}
    rows = [{'pair_kind': 'correction'}, {'pair_kind': 'identity'}]
    limits = {'mean_identity_rgb8_change_max': .5, 'worst_identity_mean_rgb8_change_max': 1.,
              'mean_correction_error_improvement_min': .1}
    fields = np.zeros((2, 1, 96, 96), np.float32)
    fields[0] = np.log2(srgb_to_linear(np.float32(135/255))/srgb_to_linear(np.float32(120/255)))
    result = selection_metrics(fields, [0, 1], pixels, rows, limits)
    assert result['correction_error_improvement'] == 1 and result['passed']
    assert result['outside_max_error'] == result['protected_max_error'] == result['identity_mean_change_rgb8'] == 0
    fields[1] = fields[0]
    failed = selection_metrics(fields, [0, 1], pixels, rows, limits)
    assert failed['correction_error_improvement'] == 1 and not failed['preservation_passed'] and not failed['passed']
