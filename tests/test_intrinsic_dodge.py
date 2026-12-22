import numpy as np
import pytest

from training.intrinsic_dodge import fit_shading, lighting_basis, predict


def fixture():
    y, x = np.mgrid[-.6:.6:128j, -.6:.6:128j]
    normals = np.stack((x, y, -np.sqrt(1-x*x-y*y)), axis=-1).astype(np.float32)
    light = np.exp2(-1.5 + lighting_basis(normals) @ np.array([.4, .3, 0, 0, .1, 0, 0, 0]))
    shading = np.repeat(light[..., None], 3, axis=-1).astype(np.float32)
    mask = np.ones((128, 128), bool)
    mask[:8] = mask[-8:] = False
    mask[:, :8] = mask[:, -8:] = False
    disk = (x+.18)**2 + (y-.12)**2 < .10**2
    return normals, shading, mask, disk


def test_fit_retains_known_geometric_lighting_and_corrects_local_shadow_direction():
    normals, shading, mask, disk = fixture()
    baseline, _, _ = fit_shading(shading, normals, mask, 'adaptive')
    assert not baseline.any()
    changed = shading.copy()
    changed[disk] *= 2**-.7
    for method in ('fixed', 'adaptive'):
        field, valid, report = fit_shading(changed, normals, mask, method)
        assert float(field[..., 0][disk].mean()) > .1
        assert np.abs(field).max() <= .25
        assert not field[~valid].any() and not field[~mask].any()
        assert report['fit_is_quality_score'] is False


def test_shading_global_scale_does_not_change_the_local_correction():
    normals, shading, mask, disk = fixture()
    shading[disk] *= 2**-.7
    first, first_mask, _ = fit_shading(shading, normals, mask)
    second, second_mask, _ = fit_shading(shading*.6, normals, mask)
    assert np.array_equal(first_mask, second_mask)
    assert np.allclose(first, second, atol=1e-6)


def test_invalid_normals_and_insufficient_shading_are_rejected():
    normals, shading, mask, _ = fixture()
    with pytest.raises(ValueError, match='unit'):
        fit_shading(shading, normals*0, mask)
    with pytest.raises(ValueError, match='Insufficient'):
        fit_shading(shading*0, normals, mask)
    bad = shading.copy()
    bad[50, 50] = np.nan
    with pytest.raises(ValueError):
        fit_shading(bad, normals, mask)


def test_rgb16_strength_and_protected_pixels(monkeypatch):
    normals, shading, mask, disk = fixture()
    shading[disk] *= 2**-.7
    protected = np.zeros_like(mask)
    protected[35:50, 35:50] = True
    monkeypatch.setattr('training.intrinsic_dodge.geometry', lambda source, faces: (
        normals, np.ones_like(mask), protected, {}))
    source = np.random.default_rng(42).integers(10000, 45000, (128, 128, 3), dtype=np.uint16)
    components = np.stack([shading, shading, shading])
    unchanged, _, _, _, _ = predict(source, components, mask, None, strength=0)
    result, field, valid, _, _ = predict(source, components, mask, None, strength=1)
    assert np.array_equal(source, unchanged)
    assert result.dtype == np.uint16 and np.any(result != source)
    assert np.array_equal(result[~valid | protected], source[~valid | protected])
    changed = np.any(result != source, axis=-1)
    assert np.any(result[changed] % 257 != 0)
    assert np.abs(field).max() <= .25
