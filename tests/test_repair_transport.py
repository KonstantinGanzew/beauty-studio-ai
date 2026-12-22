import numpy as np
import pytest

from training.repair_transport import candidates, compose, target_costs, boundary_observations


def fixture():
    rng = np.random.default_rng(42)
    source = rng.integers(80, 120, (192, 192, 3), dtype=np.uint8)
    yy, xx = np.ogrid[:192, :192]
    holes = (xx - 96) ** 2 + (yy - 96) ** 2 <= 12 ** 2
    return source, holes, np.ones(holes.shape, bool)


def test_hidden_targets_cannot_change_donors_features_or_boundary_ranking():
    source, holes, skin = fixture()
    altered = source.copy()
    altered[holes] = 255
    a, b = candidates(source, holes, skin), candidates(altered, holes, skin)
    assert len(a) == len(b) == 1
    for first, second in zip(a, b):
        assert np.array_equal(first.inputs, second.inputs)
        assert np.array_equal(first.donors, second.donors)
        assert np.array_equal(first.boundary_scores, second.boundary_scores)
        assert first.offsets_xy == second.offsets_xy
        assert not np.array_equal(target_costs(source, first), target_costs(altered, second))


def test_flat_input_is_exact_and_real_donor_pixels_are_transferred_without_blur():
    source, holes, skin = fixture()
    groups = candidates(source, holes, skin)
    restored = compose(source, groups, [0])
    assert np.array_equal(restored[~holes], source[~holes])
    group = groups[0]
    x, y = group.origin_xy
    dx, dy = group.offsets_xy[0]
    expected = (source[y + dy:y + dy + 48, x + dx:x + dx + 48].astype(np.int16) + group.corrections_rgb8[0]).clip(0, 255).astype(np.uint8)
    assert np.array_equal(restored[y:y + 48, x:x + 48][group.support], expected[group.support])
    source[:] = [61, 93, 171]
    flat = candidates(source, holes, skin)
    for choice in range(len(flat[0].donors)):
        assert np.array_equal(compose(source, flat, [choice]), source)


def test_donors_must_stay_inside_skin_and_cannot_use_another_hidden_component():
    source, holes, skin = fixture()
    skin[:, 120:] = False
    groups = candidates(source, holes, skin)
    assert groups and all(dx <= 0 for dx, _ in groups[0].offsets_xy)
    second_hole = np.zeros_like(holes)
    second_hole[90:100, 54:64] = True
    groups = candidates(source, holes | second_hole, np.ones_like(skin))
    altered = source.copy()
    altered[holes | second_hole] = 0
    alternate = candidates(altered, holes | second_hole, np.ones_like(skin))
    assert all(np.array_equal(a.inputs, b.inputs) for a, b in zip(groups, alternate))


def test_invalid_or_unavailable_donors_fail_and_empty_mask_is_identity():
    source, holes, skin = fixture()
    with pytest.raises(ValueError):
        candidates(source, holes, holes.copy())
    edge = np.zeros_like(holes)
    edge[:4, :4] = True
    with pytest.raises(ValueError):
        candidates(source, edge, skin)
    with pytest.raises(ValueError):
        compose(source, candidates(source, holes, skin), [999])
    assert np.array_equal(compose(source, candidates(source, np.zeros_like(holes), skin), []), source)


def test_boundary_metric_detects_a_flat_insert_with_no_internal_gradient():
    source, holes, _ = fixture()
    source[:] = 100
    restored = source.copy()
    restored[holes] = 110
    scores = boundary_observations(source, restored, holes)
    assert scores == {"boundary_error_rgb8": 10., "boundary_jump_rgb8": 10.}
