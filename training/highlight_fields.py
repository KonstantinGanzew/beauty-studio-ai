"""Experimental DHAN adapter: predict a coarse specular field, render original pixels.

This changes the upstream image-to-image algorithm and is not a reproduction of
its paper scores. Pooling applies to the learned correction, never to the photo.
"""
import numpy as np

from beautystudio.photometric import srgb_to_linear

from .highlight_candidates import CANDIDATES, HighlightCandidate

FIELD_LIMIT = .10
FRACTION_LIMIT = .20


def coarse_specular(source, prediction):
    if (source.dtype != np.uint8 or source.ndim != 3 or source.shape[-1] != 3
            or source.shape != prediction.shape or source.shape[0] != source.shape[1]
            or source.shape[0] not in (128, 256, 512) or not np.isfinite(prediction).all()
            or prediction.min() < 0 or prediction.max() > 1):
        raise ValueError("Expected aligned square RGB8 source and finite RGB prediction in [0,1].")
    tile = source.shape[0]
    residual = srgb_to_linear(source / 255) - srgb_to_linear(prediction)
    # Average signed residuals first: clipping before averaging would introduce
    # darkening bias from symmetric texture reconstruction errors.
    coarse = residual.reshape(tile // 8, 8, tile // 8, 8, 3).mean(axis=(1, 3))
    return np.ascontiguousarray(np.clip(coarse, 0, FIELD_LIMIT).transpose(2, 0, 1)[None])


def bound_fields(source, fields):
    """In-place full-resolution cap using the actual 8/16-bit original radiance."""
    if (source.dtype not in (np.dtype("uint8"), np.dtype("uint16"))
            or source.ndim != 3 or source.shape[-1] != 3 or fields.shape != source.shape
            or fields.dtype != np.float32 or not np.isfinite(fields).all()
            or fields.min() < 0 or fields.max() > FIELD_LIMIT + 1e-6):
        raise ValueError("Invalid source or specular field.")
    maximum = np.iinfo(source.dtype).max
    for y in range(0, source.shape[0], 256):
        band = np.s_[y:y + 256]
        cap = srgb_to_linear(source[band] / maximum) * FRACTION_LIMIT
        np.minimum(fields[band], cap, out=fields[band])
    return fields


class DhanFieldCandidate:
    module, tile, limit = "mattifier", 256, FIELD_LIMIT

    def __init__(self, directory, device="auto"):
        self.candidate = HighlightCandidate("dhan", directory, device)
        self.card = {"sha256": CANDIDATES["dhan"]["files"]["model.pth"][1],
                     "architecture": "dhan-shr-coarse-specular-v1", "production_enabled": False,
                     "pool_size": 8, "field_limit_linear_rgb": FIELD_LIMIT,
                     "fraction_limit": FRACTION_LIMIT}

    @property
    def fallback(self):
        return self.candidate.fallback

    @property
    def providers(self):
        return ["PyTorch " + self.candidate.device.upper()]

    def predict(self, inputs):
        if (inputs.shape != (1, 4, self.tile, self.tile) or not np.isfinite(inputs).all()
                or inputs.min() < 0 or inputs.max() > 1):
            raise ValueError("Expected finite RGB + editable mask in [0,1].")
        # DHAN has no semantic skin input. Mask gating belongs to the caller.
        rgb = np.rint(inputs[0, :3].transpose(1, 2, 0) * 255).astype(np.uint8)
        return coarse_specular(rgb, self.candidate.predict(rgb))

    def close(self):
        self.candidate.close()
