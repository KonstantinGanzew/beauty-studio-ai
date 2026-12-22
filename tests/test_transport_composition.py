import numpy as np
import pytest

from training.transport_composition import harmonize


def fixture():
    yy, xx = np.mgrid[:48, :48]
    source = np.stack((70 + xx, 100 + yy, 120 + xx // 2), axis=-1).astype(np.uint8)
    mask = (yy - 24) ** 2 + (xx - 24) ** 2 <= 12 ** 2
    return source, mask


def test_constant_exposure_offset_is_removed_without_destroying_donor_details():
    source, mask = fixture()
    source[20:28:2, 20:28] += 5
    donor = source + 15
    result = harmonize(source, mask, donor[None])[0]
    assert np.array_equal(result, source)


def test_hidden_target_is_irrelevant_and_outside_is_exact():
    source, mask = fixture()
    donor = np.random.default_rng(4).integers(50, 180, (2, 48, 48, 3), dtype=np.uint8)
    a = harmonize(source, mask, donor)
    altered = source.copy()
    altered[mask] = 255
    b = harmonize(altered, mask, donor)
    assert np.array_equal(a[:, mask], b[:, mask])
    assert np.array_equal(a[:, ~mask], np.broadcast_to(source[~mask], a[:, ~mask].shape))


def test_flat_and_affine_fields_reconstruct_exactly_and_boundary_support_is_rejected():
    source, mask = fixture()
    source[..., 2] = 120
    donor = np.full((2, 48, 48, 3), 130, np.uint8)
    assert np.array_equal(harmonize(source, mask, donor)[0], source)
    source[:] = [54, 89, 199]
    assert np.array_equal(harmonize(source, mask, donor)[0], source)
    mask[0, 0] = True
    with pytest.raises(ValueError):
        harmonize(source, mask, donor)


def test_complete_ranker_features_do_not_depend_on_any_hidden_component():
    from scripts.diagnose_transport_composition import corrected_groups
    rng = np.random.default_rng(16)
    source = rng.integers(60, 170, (192, 192, 3), dtype=np.uint8)
    yy, xx = np.ogrid[:192, :192]
    holes = ((yy - 96) ** 2 + (xx - 96) ** 2 <= 12 ** 2) | ((yy - 54) ** 2 + (xx - 72) ** 2 <= 6 ** 2)
    skin = np.ones(holes.shape, bool)
    original = corrected_groups(source, holes, skin)
    source[holes] = 255
    changed = corrected_groups(source, holes, skin)
    assert len(original) == len(changed) == 2
    for a, b in zip(original, changed):
        assert np.array_equal(a.inputs, b.inputs) and np.array_equal(a.donors, b.donors)
        assert np.array_equal(a.boundary_scores, b.boundary_scores)
