import numpy as np
import pytest

from training.repair_mixture import component_oracle, mix


def test_mixing_preserves_equal_endpoints_and_recovers_known_halfway_texture():
    target = np.full((16, 16, 3), 100, np.uint8)
    holes = np.zeros((16, 16), bool)
    holes[4:12, 4:12] = True
    target[4:12:2, 4:12] = 120
    first, second = target.copy(), target.copy()
    first[holes] = 2 * target[holes] - 100
    second[holes] = 100
    assert np.array_equal(mix(first, second, .5), target)
    oracle, weights, rows = component_oracle(target, first, second, holes, True)
    assert np.array_equal(oracle, target) and rows[0]['mae_rgb8'] == 0
    assert rows[0]['texture_constraint_met'] and np.array_equal(oracle[~holes], target[~holes])
    assert np.array_equal(mix(first, second, weights), oracle)


def test_unrecoverable_texture_is_explicitly_infeasible():
    target = np.full((16, 16, 3), 100, np.uint8)
    holes = np.zeros((16, 16), bool)
    holes[4:12, 4:12] = True
    target[4:12:2, 4:12] = 120
    prediction = target.copy()
    prediction[holes] = 110
    _, _, rows = component_oracle(target, prediction, prediction, holes, True)
    assert rows[0]['texture_feasible_weights'] == 0
    assert rows[0]['fallback_to_unconstrained'] and not rows[0]['texture_constraint_met']


def test_outside_changes_and_invalid_coefficients_are_rejected():
    source = np.zeros((16, 16, 3), np.uint8)
    other = source.copy()
    other[0, 0] = 1
    with pytest.raises(ValueError):
        component_oracle(source, source, other, np.zeros((16, 16), bool), False)
    for value in (np.nan, -1, 1.1):
        with pytest.raises(ValueError):
            mix(source, source, value)
