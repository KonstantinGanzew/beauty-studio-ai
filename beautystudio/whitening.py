"""Bounded tooth color correction applied only through a separately predicted neural mask."""
import numpy as np

from .imaging import sample_max
from .photometric import LUMA, SATURATION_LINEAR, linear_to_srgb, srgb_to_linear


def smoothstep(values, low, high):
    t = np.clip((values - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def whiten_linear(rgb):
    """Reduce warm chroma by <=45%, brighten by <=0.10 EV, retain white speculars.

    This is the color operator, not a tooth detector. Grayscale/blue pixels,
    near-clipped highlights and deep shadows remain unchanged.
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
        raise ValueError("Expected finite linear RGB in [0,1].")
    luminance = (rgb * LUMA).sum(axis=-1, keepdims=True)
    maximum = rgb.max(axis=-1, keepdims=True)
    yellow = np.maximum(np.minimum(rgb[..., :1], rgb[..., 1:2]) - rgb[..., 2:3], 0)
    weight = np.clip(yellow / np.maximum(maximum, .01) / .25, 0, 1)
    weight *= smoothstep(luminance, .01, .08) * (1 - smoothstep(maximum, .5, SATURATION_LINEAR))
    corrected = rgb * (1 - .45 * weight) + luminance * (.45 * weight)
    headroom = np.log2(1 / np.maximum(corrected.max(axis=-1, keepdims=True), 1e-8))
    corrected *= np.exp2(np.minimum(.10 * weight, headroom))
    # Preserve identity explicitly, including float roundoff at the protected limits.
    return np.where(weight == 0, rgb, np.clip(corrected, 0, 1))


def whiten_teeth(source, checkpoint=lambda: None):
    """Full-strength RGB8/16 effect. Composite the neural mask and strength once later."""
    maximum = sample_max(source)
    result = source.copy()
    for y in range(0, source.shape[0], 256):
        checkpoint()
        area = np.s_[y:y + 256]
        linear = srgb_to_linear(source[area] / maximum)
        corrected = whiten_linear(linear)
        result[area] = np.rint(np.clip(linear_to_srgb(corrected), 0, 1) * maximum).astype(source.dtype)
    return result
