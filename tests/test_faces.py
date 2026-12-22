import numpy as np
import pytest

from beautystudio.faces import detection_windows, rasterize_features, same_face


def geometry():
    face = np.full((478, 2), 0.5, dtype=np.float64)
    face[:2] = [[.1, .1], [.9, .9]]
    face[2:6] = [[.25, .25], [.35, .25], [.35, .35], [.25, .35]]
    face[6:10] = [[.4, .5], [.6, .5], [.6, .6], [.4, .6]]
    return face, {"eye": [2, 3, 4, 5], "mouth": [6, 7, 8, 9]}


def test_landmarks_map_to_original_nonsquare_image_without_warping():
    face, indexes = geometry()
    result = rasterize_features((200, 400), [face], 0, indexes)
    assert result.accepted == 1 and result.rejected == 0
    assert result.mask[60, 120] == 255
    assert result.mask[110, 200] == 255
    assert result.mask[60, 200] == 0
    assert result.mask[150, 200] == 0
    assert set(np.unique(result.mask)) == {0, 255}


def test_margin_expands_protection_relative_to_face_width():
    face, indexes = geometry()
    original = rasterize_features((200, 400), [face], 0, indexes)
    larger = rasterize_features((200, 400), [face], .05, indexes)
    assert larger.regions[0]["margin_pixels"] == 16
    assert np.all(larger.mask[original.mask > 0] == 255)
    assert original.mask[60, 90] == 0 and larger.mask[60, 90] == 255


def test_multiple_faces_union_masks_and_flag_capacity():
    face, indexes = geometry()
    other = face.copy()
    other[:, 0] += .35
    result = rasterize_features((200, 400), [face, other], 0, indexes)
    assert result.accepted == 2
    assert result.mask[60, 120] == result.mask[60, 260] == 255
    assert not result.at_capacity
    assert rasterize_features((200, 400), [face] * 8, 0, indexes).at_capacity


@pytest.mark.parametrize("kind", ["nan", "degenerate", "offscreen", "shape"])
def test_bad_geometry_is_rejected_without_fabricated_protection(kind):
    face, indexes = geometry()
    if kind == "nan":
        face[10, 0] = np.nan
    elif kind == "degenerate":
        face[:] = .5
    elif kind == "offscreen":
        face[:] += 5
    else:
        face = face[:400]
    result = rasterize_features((200, 400), [face], .015, indexes)
    assert result.rejected == 1 and result.accepted == 0
    assert not result.mask.any()


def test_native_search_covers_frame_edges_and_is_bounded_for_thin_images():
    windows = detection_windows(6000, 4000)
    assert windows[0] == (0, 0, 6000, 4000)
    coverage = np.zeros((4000, 6000), dtype=bool)
    for x, y, width, height in windows[1:]:
        assert width == height == 1024
        coverage[y:y + height, x:x + width] = True
    assert coverage.all()
    assert len(windows) <= 128
    assert len(detection_windows(60_000_000, 1)) == 1
    assert len(detection_windows(600_000, 100)) == 1


def test_duplicate_suppression_uses_geometry_within_one_frame():
    face, _ = geometry()
    assert same_face(face, face + .005)
    assert not same_face(face, face + [0.8, 0])
