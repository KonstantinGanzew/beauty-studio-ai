import numpy as np
import pytest

from training.skin_context import context_window, label_bands


def test_source_and_reflected_crop_share_exact_native_center():
    source = np.random.default_rng(42).integers(0, 256, (800, 900, 3), dtype=np.uint8)
    for halo in (0, 64, 192):
        real, metadata = context_window(source, [220, 210], 'source', halo)
        control, _ = context_window(source, [220, 210], 'reflect', halo)
        np.testing.assert_array_equal(real, source[210 - halo:594 + halo, 220 - halo:604 + halo])
        np.testing.assert_array_equal(control[halo:halo + 384, halo:halo + 384], source[210:594, 220:604])
        assert metadata['reflected_pixels'] == 0
        if halo:
            assert not np.array_equal(real, control)


def test_true_source_boundary_matches_numpy_reflection_without_scaling():
    source = np.random.default_rng(12).integers(0, 256, (400, 450, 3), dtype=np.uint8)
    actual, metadata = context_window(source, [0, 16], 'source', 192)
    expected = np.pad(source, ((176, 192), (192, 126), (0, 0)), mode='reflect')
    np.testing.assert_array_equal(actual, expected)
    assert metadata['real_source_pixels'] == 400 * 450
    assert metadata['reflected_pixels'] == 768 * 768 - 400 * 450
    with pytest.raises(ValueError):
        context_window(source, [0, 16], 'source', 65)
    with pytest.raises(ValueError):
        context_window(source, [70, 16], 'source', 64)


def test_edge_and_interior_partition_known_labels_without_marking_unknown():
    labels = np.full((384, 384), 255, np.uint8)
    labels[0, 0], labels[63, 63], labels[64, 64], labels[319, 319], labels[320, 320] = 1, 0, 1, 0, 1
    bands = label_bands(labels)
    for value in (0, 1):
        assert np.sum(bands['edge64'] == value) + np.sum(bands['interior'] == value) == np.sum(labels == value)
    assert not np.any((bands['edge64'] != 255) & (bands['interior'] != 255))
    assert bands['edge64'][63, 63] == 0 and bands['interior'][64, 64] == 1
    assert np.all(bands['edge64'][labels == 255] == 255)
