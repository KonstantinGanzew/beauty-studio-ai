import json
from types import SimpleNamespace

import numpy as np
import pytest

from beautystudio.imaging import composite
from beautystudio.photometric import LUMA, SATURATION_LINEAR
from beautystudio.teeth import INNER_LIPS, TeethEngine, face_regions
from beautystudio.whitening import whiten_linear, whiten_teeth


def mouth_geometry(opened=True):
    from beautystudio.faces import feature_indexes
    points = np.full((478, 2), .5)
    points[0:2] = [[.2, .15], [.8, .85]]
    indexes = feature_indexes()
    for name in ("left_eye", "right_eye", "left_eyebrow", "right_eyebrow"):
        points[indexes[name]] = [.5, .3]
    theta = np.linspace(np.pi, -np.pi, len(INNER_LIPS), endpoint=False)
    points[INNER_LIPS] = np.stack([.5 + .16 * np.cos(theta), .62 - .06 * np.sin(theta)], axis=-1)
    points[78], points[308] = [.34, .62], [.66, .62]
    points[13], points[14] = [.5, .56], [.5, .68 if opened else .56]
    return points


def test_closed_or_invalid_mouth_is_skipped_before_neural_parsing():
    regions = face_regions((300, 500), [mouth_geometry(False), np.full((478, 2), np.nan)])
    assert len(regions) == 1 and not regions[0]["open"]
    assert json.dumps([{k: v for k, v in regions[0].items() if k != "mouth"}])
    parser = SimpleNamespace(session=SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"]),
                             card={"sha256": "fixture"}, fallback=None)
    parser.probabilities = lambda x: pytest.fail("Closed mouth must not invoke parser")
    faces = SimpleNamespace(search_windows=1, search_limited=False)
    result = TeethEngine(parser, faces).predict(np.zeros((300, 500, 3), np.uint8), landmarks=[mouth_geometry(False)])
    assert not result.probability.any()


def test_aggressive_parser_is_confined_to_inner_mouth_and_does_not_protect_all_teeth():
    parser = SimpleNamespace(session=SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"]),
                             card={"sha256": "fixture"}, fallback=None)
    probabilities = np.zeros((1024, 1024, 8), np.float32)
    probabilities[..., 7] = 1
    parser.probabilities = lambda x: probabilities
    faces = SimpleNamespace(search_windows=1, search_limited=False)
    source = np.zeros((300, 500, 3), np.uint8)
    geometry = mouth_geometry(True)
    result = TeethEngine(parser, faces).predict(source, landmarks=[geometry])
    region = face_regions(source.shape[:2], [geometry])[0]
    x0, y0, x1, y1 = region["bounds"]
    expected_support = np.zeros(source.shape[:2], bool)
    expected_support[y0:y1, x0:x1] = region["mouth"] > 0
    assert result.probability.any()
    assert not result.probability[~expected_support].any()
    assert not result.probability[result.protected > 0].any()
    json.dumps(result.report)
    with pytest.raises(RuntimeError, match="cancel"):
        TeethEngine(parser, faces).predict(source, checkpoint=lambda: (_ for _ in ()).throw(RuntimeError("cancel")))


def test_whitening_reduces_warm_chroma_and_bounds_luminance_without_flattening():
    rng = np.random.default_rng(42)
    image = rng.uniform(.10, .45, (39, 43, 3)).astype(np.float32)
    image[..., 2] *= .5
    result = whiten_linear(image)
    y = (image * LUMA).sum(-1, keepdims=True)
    corrected_y = (result * LUMA).sum(-1, keepdims=True)
    assert np.all(corrected_y >= y - 1e-7)
    assert np.all(corrected_y <= y * 2 ** .1 + 1e-7)
    assert np.all(np.linalg.norm(result - corrected_y, axis=-1) <= np.linalg.norm(image - y, axis=-1) + 1e-7)
    assert result.max() <= 1 and result.min() >= 0
    assert corrected_y.std() > y.std() * .9  # No flat-white replacement of tonal structure.


def test_whitening_preserves_gray_blue_highlights_and_deep_shadows():
    image = np.array([[[.3, .3, .3], [.2, .2, .4], [.98, .5, .3], [.005, .004, .002],
                       [SATURATION_LINEAR, .5, .3], [0, 0, 0]]], dtype=np.float32)
    assert np.array_equal(whiten_linear(image), image)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_whitening_mask_strength_depth_and_outside_identity(dtype):
    maximum = np.iinfo(dtype).max
    source = np.tile(np.array([.8, .75, .55]) * maximum, (300, 40, 1)).round().astype(dtype)
    if dtype == np.uint16:
        source[20:40, :, 0] += 13
    mask = np.zeros(source.shape[:2], np.uint8)
    mask[10:290, 5:35] = 255
    effect = whiten_teeth(source)
    result = composite(source, effect, mask, .5)
    assert result.dtype == source.dtype
    assert np.array_equal(result[mask == 0], source[mask == 0])
    assert (result[mask > 0] != source[mask > 0]).any()
    assert np.array_equal(composite(source, effect, mask, 0), source)
