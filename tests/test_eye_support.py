from types import SimpleNamespace

import numpy as np
import pytest

from training.eye_regions import EYE_LOOPS, IRIS_POINTS, eye_regions
from training.eye_support import predict_eye_support


def face_fixture(eye_width=56, eye_height=24):
    points = np.full((478, 2), 128., np.float64)
    angles = np.linspace(np.pi, 3 * np.pi, 16, endpoint=False)
    for side, center in [('right', np.array([76., 110.])), ('left', np.array([180., 110.]))]:
        points[list(EYE_LOOPS[side])] = center + np.column_stack((np.cos(angles) * eye_width / 2,
                                                                np.sin(angles) * eye_height / 2))
        points[list(IRIS_POINTS[side])] = center + np.array([[0, 0], [12, 0], [0, -12], [-12, 0], [0, 12]])
    return points / 256


def test_native_eye_geometry_excludes_iris_and_rejects_closed_small_or_invalid_eyes():
    face = face_fixture()
    regions = eye_regions((256, 256), [face])
    assert len(regions) == 1 and len(regions[0]['sides']) == 2
    region = regions[0]
    assert region['geometry_support'].any()
    assert not ((region['geometry_support'] > 0) & (region['protected_iris'] > 0)).any()
    assert eye_regions((256, 256), [face_fixture(eye_height=1)]) == []
    assert eye_regions((256, 256), [face_fixture(eye_width=20)]) == []
    face[0, 0] = np.nan
    assert eye_regions((256, 256), [face, np.zeros((478, 3))]) == []


@pytest.mark.parametrize('context,count', [('pair', 1), ('single', 2)])
def test_eye_crops_are_bounded_and_native_coordinates_agree_across_scaling(context, count):
    first = eye_regions((256, 256), [face_fixture()], context)
    second = eye_regions((512, 512), [face_fixture()], context)
    assert len(first) == len(second) == count
    for a, b in zip(first, second, strict=True):
        assert np.max(np.abs(np.array(a['bounds']) * 2 - b['bounds'])) <= 1
        x0, y0, x1, y1 = a['bounds']
        assert 0 <= x0 < x1 <= 256 and 0 <= y0 < y1 <= 256
        assert a['geometry_support'].shape == (y1 - y0, x1 - x0)


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_proposals_protect_iris_catchlights_and_never_mutate_rgb(dtype):
    source = np.full((256, 256, 3), 140, np.uint8)
    source[106:113, 96:101] = 255
    source = source.astype(dtype) * (257 if dtype == np.uint16 else 1)
    original = source.copy()
    opening = SimpleNamespace(kind='eyelid', probability=lambda image, gray: np.ones((256, 256), np.float32))
    iris = SimpleNamespace(kind='iris', probability=lambda image, gray: np.zeros((256, 256), np.float32))
    result = predict_eye_support(source, [face_fixture()], opening, iris)
    assert result.candidate.any()
    assert not result.candidate[110, 76] and not result.candidate[110, 180]
    assert not result.candidate[106:113, 96:101].any()
    assert not ((result.candidate > 0) & (result.protected > 0)).any()
    np.testing.assert_array_equal(source, original)


def test_ambiguous_neural_iris_excludes_every_candidate_and_cancel_propagates():
    source = np.full((256, 256, 3), 140, np.uint8)
    opening = SimpleNamespace(kind='eyelid', probability=lambda image, gray: np.ones((256, 256), np.float32))
    iris = SimpleNamespace(kind='iris', probability=lambda image, gray: np.full((256, 256), .06, np.float32))
    assert not predict_eye_support(source, [face_fixture()], opening, iris).candidate.any()
    with pytest.raises(ValueError, match='interchangeable'):
        predict_eye_support(source, [face_fixture()], iris, opening)

    def cancelled():
        raise RuntimeError('cancelled')

    with pytest.raises(RuntimeError, match='cancelled'):
        predict_eye_support(source, [face_fixture()], opening, iris, checkpoint=cancelled)


def test_semantic_gate_only_removes_candidates_and_invalid_probabilities_fail():
    source = np.full((256, 256, 3), 140, np.uint8)
    opening = SimpleNamespace(kind='eyelid', probability=lambda image, gray: np.ones((256, 256), np.float32))
    iris = SimpleNamespace(kind='iris', probability=lambda image, gray: np.zeros((256, 256), np.float32))
    ungated = predict_eye_support(source, [face_fixture()], opening, iris)
    semantic = np.ones((256, 256), np.float32)
    semantic[:, :128] = .94
    gated = predict_eye_support(source, [face_fixture()], opening, iris, semantic_eye=semantic)
    assert not gated.candidate[:, :128].any() and gated.candidate[:, 128:].any()
    assert np.all(gated.candidate <= ungated.candidate)
    assert not ((gated.candidate > 0) & (gated.protected > 0)).any()
    with pytest.raises(ValueError, match='Semantic'):
        predict_eye_support(source, [face_fixture()], opening, iris, semantic_eye=semantic[:1])
    semantic[0, 0] = np.nan
    with pytest.raises(ValueError, match='Semantic'):
        predict_eye_support(source, [face_fixture()], opening, iris, semantic_eye=semantic)
