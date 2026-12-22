"""Encoded precision, compositing and real model interoperability."""
import struct
import zlib
from threading import Event

import cv2
import numpy as np
import pytest
from PIL import Image, ImageCms

from beautystudio.engines import FaceEngine, HealEngine, SkinEngine
from beautystudio.imaging import (
    as_rgb8, composite, load_mask, load_rgb, orient_cli_image, outside_mask_error, png_bit_depth,
    save_rgb,
)
from training.data import read_rgb


def pixels():
    return np.random.default_rng(16).integers(0, 65536, (71, 83, 3), dtype=np.uint16)


def test_rgb16_roundtrip_preserves_every_sample_icc_and_channel_order(tmp_path):
    source = pixels()
    path = tmp_path / "портрет 16.png"
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    save_rgb(path, source, profile)
    actual, actual_profile = load_rgb(path)
    assert png_bit_depth(path) == 16
    assert actual_profile == profile
    assert np.array_equal(actual, source)
    assert np.array_equal(cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), -1)[..., ::-1], source)
    assert np.count_nonzero(actual % 257) > actual.size * .9
    with Image.open(path) as image:
        assert image.info["icc_profile"] == profile
        image.verify()


def test_rgb16_composite_matches_float_reference_and_preserves_outside(tmp_path):
    source = pixels()
    effect = 65535 - source
    mask = np.zeros(source.shape[:2], np.uint8)
    mask[10:20, 30:40] = 179
    result = composite(source, effect, mask, .7)
    expected = np.rint(source.astype(float) + (effect.astype(float) - source) * (mask[..., None] / 255) * .7)
    assert result.dtype == np.uint16
    assert np.max(np.abs(result.astype(float) - expected)) <= 1
    assert outside_mask_error(result, source, mask) == 0
    assert np.array_equal(composite(source, effect, mask, 0), source)
    save_rgb(tmp_path / "result.png", result)
    assert np.array_equal(load_rgb(tmp_path / "result.png")[0], result)


def test_rgb16_error_metric_does_not_overflow_and_analysis_rounds_correctly():
    source = np.zeros((1, 7, 3), np.uint16)
    source[0, :, :] = np.array([0, 1, 128, 129, 256, 65407, 65535])[:, None]
    assert as_rgb8(source)[0, :, 0].tolist() == [0, 0, 0, 1, 1, 255, 255]
    assert outside_mask_error(np.full_like(source, 65535), source, np.zeros((1, 7), np.uint8)) == 65535


@pytest.mark.parametrize("orientation", [1, 2, 3, 4, 5, 6, 7, 8])
def test_cli_preserves_rgb16_and_normalizes_all_exif_orientations(tmp_path, orientation):
    source = pixels()
    path = tmp_path / "input.png"
    save_rgb(path, source)
    exif = Image.Exif()
    exif[274] = orientation
    payload = exif.tobytes()[6:]  # PNG eXIf contains TIFF data without Exif\0\0.
    chunk = b"eXIf" + payload
    encoded = path.read_bytes()
    path.write_bytes(encoded[:33] + struct.pack(">I", len(payload)) + chunk
                     + struct.pack(">I", zlib.crc32(chunk) & 0xFFFFFFFF) + encoded[33:])
    if orientation != 1:
        with pytest.raises(ValueError, match="EXIF"):
            load_rgb(path)
    destination = tmp_path / "upright.png"
    orient_cli_image(path, destination)
    actual, profile = load_rgb(destination)
    assert actual.dtype == np.uint16 and profile
    # Pillow safely handles a single uint16 channel, providing an independent
    # orientation reference without the RGB16 truncation this codec avoids.
    operation = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
                 4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
                 6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
                 8: Image.Transpose.ROTATE_90}
    expected = np.stack([np.array(Image.fromarray(source[..., c]).transpose(operation[orientation]))
                         if orientation != 1 else source[..., c] for c in range(3)], axis=-1)
    assert np.array_equal(actual, expected)


def test_training_rejects_rgb16_instead_of_silently_truncating(tmp_path):
    path = tmp_path / "input.png"
    save_rgb(path, pixels())
    with pytest.raises(ValueError, match="RGB8"):
        read_rgb(path)
    with pytest.raises(ValueError, match="маска"):
        load_mask(path, pixels().shape[:2])


def test_cli_still_converts_grayscale8_without_accepting_grayscale16(tmp_path):
    source, destination = tmp_path / "input.png", tmp_path / "output.png"
    Image.new("L", (10, 10), 127).save(source)
    orient_cli_image(source, destination)
    assert np.all(load_rgb(destination)[0] == 127)
    Image.fromarray(np.full((10, 10), 40001, np.uint16)).save(source)
    with pytest.raises(ValueError, match="RGB"):
        orient_cli_image(source, destination)


def test_transparent_color_key_png_is_rejected(tmp_path):
    path = tmp_path / "input.png"
    Image.new("RGB", (5, 5)).save(path, transparency=(0, 0, 0))
    with pytest.raises(ValueError, match="RGB"):
        load_rgb(path)


@pytest.mark.models
def test_real_models_accept_rgb16_and_lama_retains_sub_8bit_levels():
    source = np.full((160, 180, 3), [43701, 35999, 30851], np.uint16)
    source[75:85, 85:95] = [51401, 5141, 10283]
    mask = np.zeros(source.shape[:2], np.uint8)
    mask[72:88, 82:98] = 255
    heal = HealEngine(device="cpu")
    result = heal.predict(source, mask, Event(), lambda *args: None)
    assert result.dtype == np.uint16
    assert np.array_equal(source[mask == 0], result[mask == 0])
    assert np.count_nonzero(result[mask > 0] % 257) > np.count_nonzero(mask)
    assert np.abs(result[75:85, 85:95].astype(float) - [43701, 35999, 30851]).mean() < 5000
    skin, faces = SkinEngine(), FaceEngine()
    try:
        confidence = skin.predict(source)
        assert confidence.shape == mask.shape and np.isfinite(confidence).all()
        assert not faces.protect(source).mask.any()
    finally:
        skin.close()
        faces.close()
