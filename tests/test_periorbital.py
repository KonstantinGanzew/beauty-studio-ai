from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from training.eye_regions import EYE_LOOPS, IRIS_POINTS
from training.periorbital import (PeriorbitalCandidate, periorbital_regions, prepare_eye_tensor,
                                 predict_periorbital_support)


def face_fixture():
    points = np.full((478, 2), 128., np.float64)
    angles = np.linspace(np.pi, 3 * np.pi, 16, endpoint=False)
    for side, center in [('right', np.array([76., 110.])), ('left', np.array([180., 110.]))]:
        points[list(EYE_LOOPS[side])] = center + np.column_stack((28 * np.cos(angles), 12 * np.sin(angles)))
        points[list(IRIS_POINTS[side])] = center + np.array([[0, 0], [12, 0], [0, -12], [-12, 0], [0, 12]])
    points[139] = [30, 95]
    points[383] = [225, 95]
    points[104] = [128, 70]
    points[345] = [128, 145]
    return points / 256


def model_fixture(sclera=1., iris=0., caruncle=0., lid=0.):
    probabilities = np.zeros((256, 256, 6), np.float32)
    probabilities[..., 2:] = [sclera, iris, caruncle, lid]
    return SimpleNamespace(probabilities=lambda image: probabilities.copy())


def test_preprocessing_matches_publisher_pil_and_torchvision_transforms():
    transforms = pytest.importorskip('torchvision.transforms')
    source = np.random.default_rng(42).integers(0, 256, (83, 91, 3), dtype=np.uint8)
    expected = transforms.Compose([transforms.ToTensor(), transforms.Normalize((.5, .5, .5), (.5, .5, .5))])(
        Image.fromarray(source).resize((256, 256)))
    actual = prepare_eye_tensor(source)
    np.testing.assert_array_equal(actual, expected.numpy()[None])
    assert actual.dtype == np.float32 and actual.flags.c_contiguous
    native16 = source.astype(np.uint16) * 257
    np.testing.assert_array_equal(prepare_eye_tensor(native16), actual)
    with pytest.raises(ValueError):
        prepare_eye_tensor(source.astype(np.float32))


def test_publisher_crop_half_split_preserves_odd_middle_column_gap():
    regions = periorbital_regions((256, 256), [face_fixture()])
    assert [row['bounds'] for row in regions] == [(30, 70, 127, 145), (128, 70, 225, 145)]
    assert [row['side'] for row in regions] == ['right', 'left']
    clipped = face_fixture()
    clipped[139, 0] = -.1
    assert periorbital_regions((256, 256), [clipped])[0]['bounds'][0] == 0
    missing = face_fixture()
    missing[104, 1] = .8
    assert periorbital_regions((256, 256), [missing]) == []
    missing[0, 0] = np.nan
    assert periorbital_regions((256, 256), [missing]) == []


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_candidate_preserves_native_rgb_and_excludes_iris_blinks_and_catchlights(dtype):
    source = np.full((256, 256, 3), 140, np.uint8)
    source[106:113, 96:101] = 255
    source = source.astype(dtype) * (257 if dtype == np.uint16 else 1)
    before = source.copy()
    result = predict_periorbital_support(source, [face_fixture()], model_fixture())
    assert len(result.parts) == 2 and result.candidate.any()
    assert not result.candidate[110, 76] and not result.candidate[110, 180]
    assert not result.candidate[106:113, 96:101].any()
    assert not result.candidate[:, 127].any()
    assert not ((result.candidate > 0) & (result.protected > 0)).any()
    np.testing.assert_array_equal(source, before)
    closed = face_fixture()
    closed[list(EYE_LOOPS['right']), 1] = 110 / 256
    closed[list(EYE_LOOPS['left']), 1] = 110 / 256
    assert not predict_periorbital_support(source, [closed], model_fixture()).candidate.any()


@pytest.mark.parametrize('protected_class', ['iris', 'caruncle', 'lid'])
def test_small_uncertainty_in_each_protected_class_excludes_sclera(protected_class):
    source = np.full((256, 256, 3), 140, np.uint8)
    ambiguous = model_fixture(sclera=.95, **{protected_class: .05})
    assert not predict_periorbital_support(source, [face_fixture()], ambiguous).candidate.any()


def test_semantic_intersection_only_removes_support_and_cancel_is_not_swallowed():
    source = np.full((256, 256, 3), 140, np.uint8)
    baseline = predict_periorbital_support(source, [face_fixture()], model_fixture())
    semantic = np.ones((256, 256), np.float32)
    semantic[:, :128] = .94
    gated = predict_periorbital_support(source, [face_fixture()], model_fixture(), semantic_eye=semantic)
    assert np.all(gated.candidate <= baseline.candidate)
    assert not gated.candidate[:, :128].any() and gated.candidate[:, 128:].any()
    with pytest.raises(ValueError, match='Semantic'):
        predict_periorbital_support(source, [face_fixture()], model_fixture(), semantic_eye=semantic[:2])

    def cancel():
        raise RuntimeError('cancelled')

    with pytest.raises(RuntimeError, match='cancelled'):
        predict_periorbital_support(source, [face_fixture()], model_fixture(), checkpoint=cancel)


def test_invalid_probability_distribution_fails_before_mask_creation():
    source = np.full((256, 256, 3), 140, np.uint8)
    for wrong in (model_fixture(sclera=.6), model_fixture(sclera=float('nan'))):
        with pytest.raises(ValueError, match='probabilities'):
            predict_periorbital_support(source, [face_fixture()], wrong)


def test_runtime_rejects_bad_tensor_and_non_probability_output():
    runtime = PeriorbitalCandidate.__new__(PeriorbitalCandidate)
    runtime.session = SimpleNamespace(run=lambda *args: [np.ones((1, 6, 256, 256), np.float32)])
    with pytest.raises(ValueError, match='Expected finite'):
        runtime.predict_tensor(np.full((1, 3, 256, 256), 255., np.float32))
    with pytest.raises(ValueError, match='probabilities'):
        runtime.predict_tensor(np.zeros((1, 3, 256, 256), np.float32))
