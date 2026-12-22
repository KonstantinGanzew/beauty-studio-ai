import numpy as np
import pytest

from training.donor_symmetry import mean_logits, orbit_scores, transform
from training.repair_transport import DonorGroup, target_costs


def test_permutations_are_distinct_invertible_and_do_not_mutate_inputs():
    original = np.arange(48 * 48, dtype=np.int32).reshape(48, 48)
    variants = [transform(original, i) for i in range(8)]
    assert len({array.tobytes() for array in variants}) == 8
    for array in variants:
        assert sorted(array.ravel()) == sorted(original.ravel())
        assert any(np.array_equal(transform(array, i), original) for i in range(8))
    variants[0][0, 0] = -1
    assert original[0, 0] == 0
    with pytest.raises(ValueError):
        transform(original, 8)


def test_reference_costs_and_hidden_pixel_exclusion_survive_every_orientation():
    rng = np.random.default_rng(42)
    source = rng.integers(0, 256, (48, 48, 3), dtype=np.uint8)
    yy, xx = np.ogrid[:48, :48]
    support = (xx - 23) ** 2 + (yy - 25) ** 2 <= 6 ** 2
    donors = rng.integers(0, 256, (3, 48, 48, 3), dtype=np.uint8)
    observed = source.copy()
    observed[support] = 0
    group = DonorGroup((0, 0), support, np.array([]), donors, [], [], np.array([]))
    reference = target_costs(source, group)
    for i in range(8):
        rotated_source = transform(source.transpose(2, 0, 1), i).transpose(1, 2, 0)
        rotated_donors = transform(donors.transpose(0, 3, 1, 2), i).transpose(0, 2, 3, 1)
        mask = transform(support, i)
        current = DonorGroup((0, 0), mask, np.array([]), rotated_donors, [], [], np.array([]))
        assert np.array_equal(target_costs(rotated_source, current), reference)
        visible = transform(observed.transpose(2, 0, 1), i).transpose(1, 2, 0)
        assert not visible[mask].any()


def test_orbit_mean_is_invariant_for_direction_sensitive_scores_and_rejects_bad_outputs():
    rng = np.random.default_rng(19)
    inputs = rng.integers(0, 256, (4, 9, 48, 48), dtype=np.uint8)
    def predictor(values):
        return (values[:, 0, 5, 9].astype(np.float64) + 2 * values[:, 3, 18, 30].astype(np.float64))
    expected = mean_logits(orbit_scores(predictor, inputs))
    for i in range(8):
        assert np.array_equal(mean_logits(orbit_scores(predictor, transform(inputs, i))), expected)
    with pytest.raises(ValueError):
        orbit_scores(lambda values: np.zeros((len(values), 1)), inputs)
    with pytest.raises(ValueError):
        orbit_scores(lambda values: np.full(len(values), np.nan), inputs)
