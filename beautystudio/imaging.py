"""Image contracts and compositing. No image smoothing is used for retouching."""

from io import BytesIO
from pathlib import Path
import struct
import zlib

import numpy as np
from PIL import Image, ImageCms, ImageOps

MAX_PIXELS = 60_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


def png_bit_depth(path: Path) -> int:
    """Inspect the encoded depth: Pillow's RGB mode hides 16-bit PNG samples."""
    with path.open("rb") as stream:
        header = stream.read(33)
    if (len(header) != 33 or header[:8] != b"\x89PNG\r\n\x1a\n"
            or header[8:16] != b"\0\0\0\rIHDR" or header[25] != 2
            or header[24] not in (8, 16)):
        raise ValueError("Нужен PNG RGB 8/16 bit без прозрачности, экспортированный панелью.")
    width, height = struct.unpack(">II", header[16:24])
    if not width or not height or width * height > MAX_PIXELS:
        raise ValueError("Прототип поддерживает изображения до 60 мегапикселей.")
    return header[24]


def sample_max(pixels: np.ndarray) -> int:
    if pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.dtype not in (np.uint8, np.uint16):
        raise ValueError("Expected RGB uint8 or uint16 pixels.")
    return int(np.iinfo(pixels.dtype).max)


def as_rgb8(pixels: np.ndarray) -> np.ndarray:
    """Explicit analysis/display copy only; never used as the HEAL source."""
    if sample_max(pixels) == 255:
        return pixels
    result = np.empty(pixels.shape, np.uint8)
    for y in range(0, pixels.shape[0], 256):
        result[y:y + 256] = ((pixels[y:y + 256].astype(np.uint32) + 128) // 257).astype(np.uint8)
    return result


def load_rgb(path: Path, *, allow_orientation: bool = False) -> tuple[np.ndarray, bytes | None]:
    depth = png_bit_depth(path)
    with Image.open(path) as image:
        if image.mode != "RGB" or "transparency" in image.info or getattr(image, "n_frames", 1) != 1:
            raise ValueError("Нужен непрозрачный статический PNG RGB 8/16 bit.")
        if not allow_orientation and image.getexif().get(274, 1) != 1:
            raise ValueError("Сначала примените EXIF-ориентацию: координаты маски должны совпадать.")
        profile = image.info.get("icc_profile")
        if profile:
            name = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(BytesIO(profile))).strip()
            if name not in ("sRGB IEC61966-2.1", "sRGB built-in"):
                raise ValueError("Для прототипа нужен sRGB. Сначала преобразуйте копию в sRGB.")
        if depth == 8:
            return np.array(image), profile
        shape = (image.height, image.width, 3)
    # Verify chunks independently, without a Pillow RGB8 decode.
    with Image.open(path) as image:
        image.verify()
    import cv2

    decoded = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
    if decoded is None or decoded.dtype != np.uint16 or decoded.shape != shape:
        raise ValueError("Не удалось прочитать RGB 16 bit PNG без потери точности.")
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB), profile


def outside_mask_error(result: np.ndarray, source: np.ndarray, mask: np.ndarray) -> int:
    maximum = 0
    for y in range(0, source.shape[0], 256):
        unchanged = mask[y:y + 256] == 0
        if unchanged.any():
            error = np.abs(result[y:y + 256][unchanged].astype(np.int32)
                           - source[y:y + 256][unchanged].astype(np.int32))
            maximum = max(maximum, int(error.max()))
    return maximum


def load_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as image:
        if image.size != (shape[1], shape[0]):
            raise ValueError("Размер маски не совпадает с размером снимка.")
        if (image.format != "PNG" or image.mode not in ("L", "RGB")
                or "transparency" in image.info or (image.mode == "RGB" and png_bit_depth(path) != 8)):
            raise ValueError("Нужна непрозрачная маска: белое = обработать, чёрное = сохранить.")
        return np.array(image.convert("L"))


def save_rgb(path: Path, pixels: np.ndarray, profile: bytes | None = None) -> None:
    if sample_max(pixels) == 255:
        Image.fromarray(pixels).save(path, icc_profile=profile)
        return
    import cv2

    ok, encoded = cv2.imencode(".png", pixels[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 6])
    if not ok:
        raise ValueError("Не удалось сохранить RGB 16 bit PNG.")
    # OpenCV preserves uint16 samples but omits ICC metadata. Insert the iCCP
    # chunk after IHDR per PNG 11.3.2.3; never resave RGB16 through Pillow.
    with path.open("wb") as stream:
        stream.write(encoded[:33])
        if profile:
            payload = b"ICC Profile\0\0" + zlib.compress(profile)
            chunk = b"iCCP" + payload
            stream.write(struct.pack(">I", len(payload)) + chunk
                         + struct.pack(">I", zlib.crc32(chunk) & 0xFFFFFFFF))
        stream.write(encoded[33:])


def composite(source: np.ndarray, effect: np.ndarray, mask: np.ndarray, strength: float) -> np.ndarray:
    maximum = sample_max(source)
    if effect.shape != source.shape or effect.dtype != source.dtype:
        raise ValueError("Effect geometry and sample depth must match the source.")
    # Row chunks keep large portraits from creating several full-size float arrays.
    result = source.copy()
    for y in range(0, source.shape[0], 256):
        alpha = (mask[y:y + 256].astype(np.float32) / 255 * strength)[..., None]
        block = source[y:y + 256].astype(np.float32)
        blended = block + (effect[y:y + 256].astype(np.float32) - block) * alpha
        result[y:y + 256] = np.clip(np.rint(blended), 0, maximum).astype(source.dtype)
    return result


def thumbnail(pixels: np.ndarray, path: Path, profile: bytes | None = None) -> None:
    image = Image.fromarray(as_rgb8(pixels))
    image.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
    # Preview is sRGB even when a CLI source carries a different profile.
    if profile:
        image = ImageCms.profileToProfile(
            image, ImageCms.ImageCmsProfile(BytesIO(profile)), ImageCms.createProfile("sRGB"),
            outputMode="RGB",
        )
    image.save(path)


def skin_overlay(source: np.ndarray, mask: np.ndarray, tint=(133, 214, 183)) -> np.ndarray:
    source = as_rgb8(source)
    color = np.empty_like(source)
    color[:] = tint
    return composite(source, color, mask, 0.45)


def feather_inside(mask: np.ndarray, pixels: int = 2) -> np.ndarray:
    """Feather only the mask, inward. Never expand the editable area."""
    if pixels == 0:
        return mask.copy()
    import cv2

    binary = (mask > 0).astype(np.uint8)
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
    alpha = np.minimum(distance / pixels, 1.0)
    return np.rint(mask.astype(np.float32) * alpha).astype(np.uint8)


def pad_tile(array: np.ndarray, x: int, y: int, size: int = 512) -> np.ndarray:
    height, width = array.shape[:2]
    tile = array[max(0, y):min(height, y + size), max(0, x):min(width, x + size)]
    padding = [(max(0, -y), max(0, y + size - height)),
               (max(0, -x), max(0, x + size - width))]
    if array.ndim == 3:
        padding.append((0, 0))
        return np.pad(tile, padding, mode="edge")
    return np.pad(tile, padding, mode="constant")


def orient_cli_image(source: Path, destination: Path) -> None:
    """Normalize orientation; RGB16 PNG retains its depth and requires sRGB."""
    with Image.open(source) as image:
        encoded_depth = 8
        if image.format == "PNG":
            with source.open("rb") as stream:
                encoded_depth = stream.read(25)[24]
        if image.format == "PNG" and encoded_depth == 16:
            pixels, profile = load_rgb(source, allow_orientation=True)
            orientation = image.getexif().get(274, 1)
            if orientation == 2:
                pixels = pixels[:, ::-1]
            elif orientation == 3:
                pixels = pixels[::-1, ::-1]
            elif orientation == 4:
                pixels = pixels[::-1]
            elif orientation == 5:
                pixels = pixels.transpose(1, 0, 2)
            elif orientation == 6:
                pixels = np.rot90(pixels, -1)
            elif orientation == 7:
                pixels = pixels.transpose(1, 0, 2)[::-1, ::-1]
            elif orientation == 8:
                pixels = np.rot90(pixels)
            elif orientation != 1:
                raise ValueError("Неизвестная EXIF-ориентация.")
            profile = profile or ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
            save_rgb(destination, pixels, profile)
            return
        if image.mode in ("I", "F", "I;16", "I;16B", "I;16L") or (
                image.format == "TIFF" and max(image.tag_v2.get(258, (8,))) > 8):
            raise ValueError("Для 16-битного CLI-ввода сохраните RGB PNG 16 bit sRGB в редакторе.")
        image = ImageOps.exif_transpose(image)
        if image.info.get("icc_profile"):
            image = ImageCms.profileToProfile(
                image, ImageCms.ImageCmsProfile(BytesIO(image.info["icc_profile"])),
                ImageCms.createProfile("sRGB"), outputMode="RGB",
            )
        else:
            image = image.convert("RGB")
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        image.save(destination, icc_profile=profile)
