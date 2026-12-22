import numpy as np
import pytest

from training.skin_augmentation import VIEWS, transform


def fixture():
    rgb = np.arange(48, dtype=np.uint8).reshape(4, 4, 3) * 5
    labels = np.array([[1, 255, 0, 255], [0, 1, 255, 255], [255, 255, 255, 0], [1, 0, 255, 255]], dtype=np.uint8)
    return rgb, labels


def test_geometry_keeps_pixel_label_correspondence_and_unknowns():
    rgb, labels = fixture()
    for name in VIEWS:
        changed, marks = transform(rgb, labels, name)
        assert not np.shares_memory(rgb, changed) and not np.shares_memory(labels, marks)
        np.testing.assert_array_equal(np.unique(marks, return_counts=True)[1], np.unique(labels, return_counts=True)[1])
        if name == "flip_horizontal":
            np.testing.assert_array_equal(changed[:, ::-1], rgb)
            np.testing.assert_array_equal(marks[:, ::-1], labels)
        elif name == "rotate90":
            np.testing.assert_array_equal(np.rot90(changed, -1), rgb)
            np.testing.assert_array_equal(np.rot90(marks, -1), labels)
        else:
            np.testing.assert_array_equal(marks, labels)
    original_rgb, original_labels = fixture()
    np.testing.assert_array_equal(rgb, original_rgb)
    np.testing.assert_array_equal(labels, original_labels)


def test_photometric_views_have_intended_exposure_without_spatial_mixing():
    rgb = np.full((4, 4, 3), 128, dtype=np.uint8)
    rgb[0, 0] = 0
    labels = np.full((4, 4), 255, dtype=np.uint8)
    dark, _ = transform(rgb, labels, "dark_warm")
    light, _ = transform(rgb, labels, "light_cool")
    assert (dark[1, 1] < 128).all() and (light[1, 1] > 128).all()
    assert dark[1, 1, 0] > dark[1, 1, 2] and light[1, 1, 0] < light[1, 1, 2]
    np.testing.assert_array_equal(dark[0, 0], [0, 0, 0])
    np.testing.assert_array_equal(light[0, 0], [0, 0, 0])


def test_unrecognized_labels_and_transform_fail_closed():
    rgb, labels = fixture()
    with pytest.raises(ValueError):
        transform(rgb, labels, "blur")
    labels[0, 0] = 2
    with pytest.raises(ValueError):
        transform(rgb, labels, "identity")
