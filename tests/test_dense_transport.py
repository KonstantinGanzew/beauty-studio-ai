import cv2
import numpy as np
import pytest

from scripts.diagnose_transport_composition import corrected_groups
from training.dense_transport import candidates, diagnostic_labels, DENSE_OFFSETS
from training.local_repair import observations
from training.repair_transport import OFFSETS, target_costs, compose


def fixture():
    source = np.random.default_rng(42).integers(60, 170, (192, 192, 3), dtype=np.uint8)
    yy, xx = np.ogrid[:192, :192]
    holes = ((yy - 96) ** 2 + (xx - 96) ** 2 <= 12 ** 2) | ((yy - 54) ** 2 + (xx - 72) ** 2 <= 6 ** 2)
    return source, holes, np.ones(holes.shape, bool)


def test_original_donors_remain_identical_in_expanded_search():
    source, holes, skin = fixture()
    assert len(DENSE_OFFSETS) == len(set(DENSE_OFFSETS)) == 288 and list(DENSE_OFFSETS[:24]) == OFFSETS
    for old, new in zip(corrected_groups(source, holes, skin), candidates(source, holes, skin)):
        n = len(old.donors)
        assert len(new.donors) > n and old.origin_xy == new.origin_xy
        assert old.offsets_xy == new.offsets_xy[:n]
        assert np.array_equal(old.inputs, new.inputs[:n]) and np.array_equal(old.donors, new.donors[:n])
        assert np.array_equal(old.boundary_scores, new.boundary_scores[:n])


def test_no_hidden_pixels_enter_inputs_and_new_donors_are_observed_skin():
    source, holes, skin = fixture()
    skin[:, 136:] = False
    before = candidates(source, holes, skin)
    source[holes] = 255
    after = candidates(source, holes, skin)
    for a, b in zip(before, after):
        assert np.array_equal(a.inputs, b.inputs) and np.array_equal(a.boundary_scores, b.boundary_scores)
        x, y = a.origin_xy
        expanded = cv2.dilate(a.support.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        for dx, dy in a.offsets_xy:
            assert np.all((skin & ~holes)[y + dy:y + dy + 48, x + dx:x + dx + 48][expanded])


def test_vectorized_diagnostic_labels_equal_independent_scalar_measurements():
    source, holes, skin = fixture()
    group = candidates(source, holes, skin)[0]
    costs, ratios, feasible = diagnostic_labels(source, group)
    assert np.array_equal(costs, target_costs(source, group))
    x, y = group.origin_xy
    expected = [observations(source[y:y + 48, x:x + 48], donor, group.support)['gradient_energy_ratio'] for donor in group.donors]
    assert ratios == expected
    assert feasible == [i for i, ratio in enumerate(expected) if .85 <= ratio <= 1.15]


def test_flat_controls_remain_exact_for_every_new_candidate():
    source, holes, skin = fixture()
    source[:] = [54, 91, 173]
    groups = candidates(source, holes, skin)
    for group in groups:
        costs, ratios, feasible = diagnostic_labels(source, group)
        assert not costs.any() and all(value is None for value in ratios) and len(feasible) == len(group.donors)
        assert all(np.array_equal(donor[group.support], source[group.origin_xy[1]:group.origin_xy[1] + 48,
                                                                     group.origin_xy[0]:group.origin_xy[0] + 48][group.support]) for donor in group.donors)
    assert np.array_equal(compose(source, groups, [len(g.donors) - 1 for g in groups]), source)


def test_unavailable_invalid_and_empty_mask_behaviour():
    source, holes, skin = fixture()
    with pytest.raises(ValueError):
        candidates(source, holes, holes.copy())
    with pytest.raises(ValueError):
        candidates(source.astype(np.float32), holes, skin)
    edge = np.zeros_like(holes)
    edge[:4, :4] = True
    with pytest.raises(ValueError):
        candidates(source, edge, skin)
    assert candidates(source, np.zeros_like(holes), skin) == []
