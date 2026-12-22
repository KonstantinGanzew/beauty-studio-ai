from types import SimpleNamespace

import numpy as np
import pytest

from beautystudio.photometric import linear_to_srgb, render_rgb
from beautystudio.volumes import PortraitVolumeEngine, fit_lighting, rasterize_normals, vertex_normals


def test_cropped_landmark_depth_is_scaled_like_width_without_changing_xy(monkeypatch):
    import beautystudio.faces as faces_module
    from beautystudio.faces import FaceEngine
    # Distinct x/y crop scales make an accidental height-based depth conversion visible.
    points = [SimpleNamespace(x=.2 + index / 2000, y=.3 + index / 3000, z=-.12) for index in range(478)]
    engine = FaceEngine()
    engine.runner = SimpleNamespace(detect=lambda image: SimpleNamespace(face_landmarks=[points]))
    monkeypatch.setattr(faces_module, 'detection_windows', lambda *args: [(100, 40, 200, 150)])
    source = np.zeros((300, 800, 3), np.uint8)
    flat = engine.landmarks(source)[0]
    spatial = engine.landmarks3d(source)[0]
    assert np.array_equal(flat, spatial[:, :2])
    assert np.allclose(spatial[:, 2], -.12 * 200 / 800)
    assert np.allclose(spatial[0, :2], [(100 + .2 * 200) / 800, (40 + .3 * 150) / 300])


def test_mesh_interpolation_preserves_plane_normals_and_uses_near_depth():
    near = np.array([[0, 0, -20], [64, 0, -20], [0, 64, -20], [64, 64, -20]], float)
    far = near.copy()
    far[:, 2] = far[:, 0] * .1
    points = np.concatenate((far, near))
    triangles = np.array([[0, 1, 2], [1, 3, 2], [4, 5, 6], [5, 7, 6]])
    normals, coverage = rasterize_normals(points, triangles, [0, 0, 64, 64], 64)
    assert coverage.all() and np.allclose(normals, [0, 0, -1])
    assert np.allclose(vertex_normals(near, triangles[:2]), [0, 0, -1])


def known_lighting():
    yy, xx = np.mgrid[-.6:.6:96j, -.6:.6:96j]
    normals = np.stack((xx, yy, -np.sqrt(1 - xx**2 - yy**2)), axis=-1).astype(np.float32)
    coefficients = np.array([-3, .6, -.3, .25])
    light = np.exp2(normals @ coefficients[1:] + coefficients[0]).astype(np.float32)
    return normals, light, coefficients


def test_robust_fit_recovers_known_light_with_local_albedo_outliers():
    normals, light, coefficients = known_lighting()
    light[20:40, 30:50] *= 2
    editable = np.ones(light.shape, bool)
    editable[:5] = False
    field, report = fit_lighting(normals, light, editable)
    fitted = np.asarray(report['coefficients'])
    # Intercept and frontal normal can be correlated. Verify the recovered
    # lighting field, not a unique decomposition into ambient/frontal light.
    expected = normals @ coefficients[1:] + coefficients[0]
    predicted = normals @ fitted[1:] + fitted[0]
    assert np.sqrt(np.mean((predicted - expected)**2)) < .025
    assert np.max(np.abs(fitted[1:3] - coefficients[1:3])) < .03
    assert report['weighted_r_squared'] > .5 and not report['fit_is_quality_score']
    assert np.abs(field).max() <= .25 and not field[:5].any()
    assert field[50, 80] > field[50, 15]


def test_flat_light_and_uninformative_geometry_are_rejected():
    normals, light, _ = known_lighting()
    with pytest.raises(ValueError, match='weak|uncertain'):
        fit_lighting(normals, np.full_like(light, .2), np.ones(light.shape, bool))
    with pytest.raises(ValueError, match='stable'):
        fit_lighting(np.broadcast_to([0, 0, -1], normals.shape), light, np.ones(light.shape, bool))
    with pytest.raises(ValueError, match='Insufficient'):
        fit_lighting(normals, light, np.zeros(light.shape, bool))


def synthetic_face(monkeypatch, dtype):
    import beautystudio.volumes as volumes
    yy, xx = np.mgrid[28:228:21j, 28:228:22j]
    zz = ((xx - 128)**2 + (yy - 128)**2) / 400
    points = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
    triangles = []
    for y in range(20):
        for x in range(21):
            a = y * 22 + x
            triangles.extend(([a, a + 1, a + 22], [a + 1, a + 23, a + 22]))
    triangles = np.asarray(triangles)
    normals, covered = rasterize_normals(points, triangles, [0, 0, 256, 256], 256)
    light = np.exp2(normals @ [.7, -.4, .3])
    maximum = np.iinfo(dtype).max
    source = np.rint(np.clip(linear_to_srgb(light[..., None] * [.22, .15, .12]), 0, 1) * maximum).astype(dtype)
    source[80:90, 80:90] = maximum
    source[150:160, 150:160] = 0
    points = np.concatenate((points, np.tile(points[-1], (478 - len(points), 1)))) / [256, 256, 256]
    protected = np.zeros((256, 256), np.uint8)
    protected[110:125, 100:160] = 255
    monkeypatch.setattr(volumes, 'mesh_triangles', lambda: triangles)
    monkeypatch.setattr(volumes, 'rasterize_features', lambda *args: SimpleNamespace(mask=protected))
    faces = SimpleNamespace(landmarks3d=lambda *args: [points], search_windows=1, search_limited=False)
    skin = SimpleNamespace(predict=lambda *args: np.ones((256, 256), np.float32))
    return source, points, faces, skin, covered


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_native_volume_fields_protect_features_clipping_and_black_and_do_not_amplify_duplicates(monkeypatch, dtype):
    source, points, faces, skin, covered = synthetic_face(monkeypatch, dtype)
    original = source.copy()
    prediction = PortraitVolumeEngine(faces, skin).predict(source)
    assert prediction.report['accepted_faces'] == 1 and prediction.mask.any()
    assert prediction.fields.shape == (*source.shape[:2], 1)
    assert np.abs(prediction.fields).max() <= .25
    assert not prediction.mask[80:90, 80:90].any() and not prediction.mask[150:160, 150:160].any()
    assert not prediction.mask[prediction.protected > 0].any()
    assert not prediction.mask[:20].any()
    result = render_rgb(source, prediction.fields, 'dodge_burn', prediction.mask > 0, prediction.protected > 0)
    assert np.array_equal(result[prediction.mask == 0], source[prediction.mask == 0])
    assert np.any(result != source) and np.array_equal(source, original)
    faces.landmarks3d = lambda *args: [points, points]
    duplicate = PortraitVolumeEngine(faces, skin).predict(source)
    assert np.array_equal(duplicate.mask, prediction.mask)
    assert np.allclose(duplicate.fields, prediction.fields, atol=1e-7)


def test_volume_cancel_and_missing_face_do_not_return_a_fake_result(monkeypatch):
    source, _, faces, skin, _ = synthetic_face(monkeypatch, np.uint8)
    def cancel():
        raise RuntimeError('cancelled')
    with pytest.raises(RuntimeError, match='cancelled'):
        PortraitVolumeEngine(faces, skin).predict(source, checkpoint=cancel)
    faces.landmarks3d = lambda *args: []
    with pytest.raises(ValueError, match='Коррекция не создана'):
        PortraitVolumeEngine(faces, skin).predict(source)
