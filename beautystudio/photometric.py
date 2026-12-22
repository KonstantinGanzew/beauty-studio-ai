"""Bounded photometric rendering of learned fields; the source texture is never replaced."""
import numpy as np

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
CHANNELS = {"dodge_burn": 1, "skin_tone": 2, "mattifier": 3}
DEFAULT_LIMIT = {"dodge_burn": 0.5, "skin_tone": 0.15, "mattifier": 0.35}
# Near sensor clipping there is no reliable diffuse target in a single image.
SATURATION_LINEAR = float(((0.98 + .055) / 1.055) ** 2.4)


def field_contract(module):
    if module == "mattifier":
        return ("field_limit_linear_rgb", "linear-rgb", ["specular-red", "specular-green", "specular-blue"],
                "linear-srgb-specular-subtraction-v1")
    if module in ("dodge_burn", "skin_tone"):
        return ("field_limit_stops", "stops", ["exposure"] if module == "dodge_burn" else
                ["red-relative-to-green", "blue-relative-to-green"], "linear-srgb-photometric-v1")
    raise ValueError("Unsupported photometric module.")


def srgb_to_linear(rgb):
    rgb = np.asarray(rgb, dtype=np.float32)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(rgb):
    rgb = np.maximum(np.asarray(rgb, dtype=np.float32), 0)
    return np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - 0.055)


def render_linear(rgb, fields, module):
    """HWC linear RGB + bounded correction fields -> linear RGB in gamut.

    Dodge/burn scales all channels equally, limiting positive EV before clipping.
    Skin tone changes red/blue gains relative to green, normalizes luminance,
    then compresses chroma toward the same-luminance neutral if needed for gamut.
    Mattifier subtracts nonnegative specular RGB, limited to 80% of each source
    channel; near-clipped pixels are unchanged. Fields are linear radiance, not EV.
    """
    if module not in CHANNELS:
        raise ValueError("Unsupported photometric module.")
    rgb = np.asarray(rgb, dtype=np.float32)
    fields = np.asarray(fields, dtype=np.float32)
    if (rgb.ndim != 3 or rgb.shape[-1] != 3 or fields.shape != (*rgb.shape[:2], CHANNELS[module])
            or not np.isfinite(rgb).all() or not np.isfinite(fields).all()
            or rgb.min() < 0 or rgb.max() > 1 or np.abs(fields).max() > 1):
        raise ValueError("Expected finite aligned linear RGB in [0,1] and field magnitude <= 1.")
    if module == "mattifier":
        if fields.min() < 0:
            raise ValueError("Specular fields must be nonnegative linear RGB.")
        corrected = rgb - np.minimum(fields, rgb * .8)
        return np.where((rgb.max(axis=-1, keepdims=True) >= SATURATION_LINEAR), rgb, corrected)
    if module == "dodge_burn":
        headroom = np.log2(1 / np.maximum(rgb.max(axis=-1, keepdims=True), 1e-8))
        return rgb * np.exp2(np.minimum(fields, headroom))
    gains = np.stack((fields[..., 0], np.zeros(rgb.shape[:2], dtype=np.float32), fields[..., 1]), axis=-1)
    adjusted = rgb * np.exp2(gains)
    luminance = (rgb * LUMA).sum(axis=-1, keepdims=True)
    adjusted *= luminance / np.maximum((adjusted * LUMA).sum(axis=-1, keepdims=True), 1e-8)
    chroma = adjusted - luminance
    # All gained channels are nonnegative; only the upper gamut boundary can be exceeded.
    bound = np.where(chroma > 0, (1 - luminance) / np.maximum(chroma, 1e-8), 1)
    compression = np.minimum(1, bound.min(axis=-1, keepdims=True))
    return np.clip(luminance + chroma * compression, 0, 1)


def render_u8(source, fields, module, editable, protected, strength=1.0):
    """RGB8 compatibility entry point used by the paired training pipeline."""
    if source.dtype != np.uint8:
        raise ValueError("Expected RGB8.")
    return render_rgb(source, fields, module, editable, protected, strength)


def render_rgb(source, fields, module, editable, protected, strength=1.0, checkpoint=lambda: None):
    """RGB8/16; preserve precision and exact identity outside the final mask."""
    if (source.dtype not in (np.dtype('uint8'), np.dtype('uint16')) or source.ndim != 3 or source.shape[-1] != 3
            or editable.shape != source.shape[:2] or protected.shape != editable.shape
            or editable.dtype != np.bool_ or protected.dtype != np.bool_
            or not np.isfinite(strength) or not 0 <= strength <= 1):
        raise ValueError("Expected RGB8/16, aligned boolean masks and strength in [0,1].")
    if (module not in CHANNELS or fields.shape != (*source.shape[:2], CHANNELS[module])
            or not np.isfinite(fields).all() or np.abs(fields).max() > 1):
        raise ValueError("Invalid photometric field.")
    if module == "mattifier" and fields.min() < 0:
        raise ValueError("Specular fields must be nonnegative linear RGB.")
    maximum = np.iinfo(source.dtype).max
    result = source.copy()
    # Pointwise rendering can run in row bands without changing its numerical result.
    # This avoids several full-frame float RGB buffers on 24--60 MP documents.
    for y in range(0, source.shape[0], 256):
        checkpoint()
        area = np.s_[y:y + 256]
        mask = editable[area] & ~protected[area]
        if not mask.any():
            continue
        corrected = render_linear(srgb_to_linear(source[area] / maximum), fields[area], module)
        effect = np.round(np.clip(linear_to_srgb(corrected), 0, 1) * maximum).astype(source.dtype)
        result[area][mask] = np.round(source[area][mask].astype(np.float32) * (1 - strength)
                                      + effect[mask].astype(np.float32) * strength).astype(source.dtype)
    return result
