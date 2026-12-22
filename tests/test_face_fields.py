from types import SimpleNamespace

import numpy as np
import pytest

from beautystudio.engines import Cancelled
from beautystudio.imaging import as_rgb8
from beautystudio.photometric import render_rgb
from training.face_fields import predict_face_fields
from training.photometric_pairs import prepare_crop


def setup_case(dtype=np.uint8):
    source = np.random.default_rng(42).integers(50, 180, (400, 440, 3), dtype=np.uint8)
    if dtype == np.uint16:
        source = source.astype(np.uint16) * 257 + 5
    labels = np.zeros(source.shape[:2], np.uint8)
    labels[60:340, 80:360] = 2
    _, editable, _, _ = prepare_crop(as_rgb8(source), labels, 128)
    assert editable.any()
    support = labels == 2
    protected = np.zeros_like(support)
    protected[100:120, 140:200] = True
    candidate = SimpleNamespace(module='dodge_burn', tile=128, limit=.5,
                                predict=lambda inputs: np.full((1, 1, 16, 16), .2, np.float32))
    return source, support, protected, candidate, [{'bounds_xyxy': [80, 60, 360, 340]}]


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_native_face_fields_preserve_source_protection_and_do_not_amplify_duplicate_faces(dtype):
    source, support, protected, candidate, regions = setup_case(dtype)
    original = source.copy()
    fields, mask, report = predict_face_fields(candidate, source, support, protected, regions)
    duplicate, same_mask, duplicate_report = predict_face_fields(candidate, source, support, protected, regions * 2)
    assert np.array_equal(fields, duplicate) and np.array_equal(mask, same_mask)
    assert report['faces'] == duplicate_report['faces'] == 1 and report['body_correction_supported'] is False
    assert not fields[protected].any() and not fields[~support].any()
    assert fields.max() <= .2 + 1e-6
    result = render_rgb(source, fields, 'dodge_burn', mask, protected)
    assert np.array_equal(source, original) and np.array_equal(result[~mask], original[~mask])
    assert np.array_equal(result[protected], original[protected]) and np.any(result[mask] != original[mask])


def test_analysis_rgb_matches_training_crop_geometry():
    source, support, protected, candidate, regions = setup_case()
    captured = []
    candidate.predict = lambda inputs: (captured.append(inputs) or np.zeros((1, 1, 16, 16), np.float32))
    predict_face_fields(candidate, source, support, protected, regions)
    labels = support.astype(np.uint8) * 2
    expected, _, _, geometry = prepare_crop(source, labels, 128)
    assert geometry['padded_side'] == 350
    np.testing.assert_allclose(captured[0][0, :3].transpose(1, 2, 0) * 255, expected, atol=1e-5, rtol=0)


@pytest.mark.parametrize('bad', ['nan', 'unbounded', 'shape', 'no_face', 'cancel'])
def test_invalid_predictions_and_cancellation_produce_no_fields(bad):
    source, support, protected, candidate, regions = setup_case()
    if bad == 'nan':
        candidate.predict = lambda inputs: np.full((1, 1, 16, 16), np.nan, np.float32)
    elif bad == 'unbounded':
        candidate.predict = lambda inputs: np.full((1, 1, 16, 16), 1, np.float32)
    elif bad == 'shape':
        candidate.predict = lambda inputs: np.zeros((1, 2, 16, 16), np.float32)
    elif bad == 'no_face':
        regions = []

    def checkpoint():
        if bad == 'cancel':
            raise Cancelled()

    with pytest.raises(Cancelled if bad == 'cancel' else ValueError):
        predict_face_fields(candidate, source, support, protected, regions, checkpoint)
