import numpy as np
import pytest
from PIL import Image

from beautystudio.imaging import composite, feather_inside, load_mask, load_rgb, pad_tile


def test_composite_preserves_every_unmasked_pixel_and_zero_strength():
    rng = np.random.default_rng(42)
    source = rng.integers(0, 256, (73, 91, 3), dtype=np.uint8)
    effect = 255 - source
    mask = np.zeros((73, 91), dtype=np.uint8)
    mask[10:30, 20:40] = 128
    actual = composite(source, effect, mask, 0.6)
    assert np.array_equal(actual[mask == 0], source[mask == 0])
    assert np.array_equal(composite(source, effect, mask, 0), source)
    expected = np.rint(source[12, 22] + (effect[12, 22].astype(float) - source[12, 22]) * (128/255) * 0.6)
    assert np.array_equal(actual[12, 22], expected)


def test_feather_cannot_expand_or_increase_the_editable_area():
    mask = np.zeros((80, 80), dtype=np.uint8)
    mask[20:40, 20:40] = 255
    actual = feather_inside(mask, 4)
    assert np.all(actual <= mask)
    assert actual[30, 30] == 255
    assert 0 < actual[20, 20] < 255


def test_padding_retains_native_pixels_at_small_image_edges():
    source = np.full((20, 40, 3), 123, dtype=np.uint8)
    mask = np.ones((20, 40), dtype=np.uint8)
    assert pad_tile(source, -64, -64).shape == (512, 512, 3)
    assert np.all(pad_tile(source, -64, -64) == 123)
    padded = pad_tile(mask, -64, -64)
    assert np.count_nonzero(padded) == 20 * 40
    assert np.all(padded[64:84, 64:104] == 1)


def test_rejects_transparent_rgb_and_wrong_mask_geometry(tmp_path):
    path = tmp_path / "input.png"
    Image.new("RGBA", (10, 10)).save(path)
    with pytest.raises(ValueError, match="RGB"):
        load_rgb(path)
    Image.new("L", (10, 10)).save(path)
    with pytest.raises(ValueError, match="Размер"):
        load_mask(path, (20, 10))
