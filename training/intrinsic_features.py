"""Target-free features from a photograph, editable support and frozen neural components."""
import cv2
import numpy as np

from beautystudio.imaging import sample_max
from beautystudio.photometric import LUMA, srgb_to_linear

GRID = 96
CHANNELS = 15
LIMIT = .8
INTRINSIC_SLICE = slice(3, 12)


def features(source, components, editable):
    maximum = sample_max(source)
    if (source.ndim != 3 or source.shape[-1] != 3 or min(source.shape[:2]) < GRID
            or components.shape != (3, *source.shape) or not np.isfinite(components).all()
            or components.min() < 0 or components.max() > 1
            or editable.shape != source.shape[:2] or editable.dtype != np.bool_ or not editable.any()):
        raise ValueError('Aligned RGB8/16, finite A/S/R components and nonempty binary support required.')
    rgb = cv2.resize(source.astype(np.float32)/maximum, (GRID, GRID), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(editable.astype(np.float32), (GRID, GRID), interpolation=cv2.INTER_AREA)
    maps = [cv2.resize(component, (GRID, GRID), interpolation=cv2.INTER_AREA) for component in components]
    encoded = [rgb*2-1, maps[0]*2-1]
    for component in maps[1:]:
        logarithm = np.log2(np.maximum(component, 1e-4))
        logarithm -= np.median(logarithm[mask > .5], axis=0) if (mask > .5).any() else 0
        encoded.append(np.clip(logarithm/4, -1, 1))
    axis = np.linspace(-1, 1, GRID, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis)
    encoded.extend((mask[..., None], np.stack((xx, yy), axis=-1)))
    result = np.concatenate(encoded, axis=-1).transpose(2, 0, 1).copy()
    if result.shape != (CHANNELS, GRID, GRID) or not np.isfinite(result).all():
        raise ValueError('Invalid intrinsic feature tensor.')
    return result.astype(np.float32)


def rgb_control(inputs):
    """Keep the same architecture and non-intrinsic inputs for the ablation."""
    result = inputs.copy()
    result[..., INTRINSIC_SLICE, :, :] = 0
    return result


def supervision(source, target, editable, protected):
    """Aligned targets are used only during training/evaluation, never feature extraction."""
    if (source.shape != target.shape or source.dtype != target.dtype
            or editable.shape != source.shape[:2] or protected.shape != editable.shape
            or editable.dtype != np.bool_ or protected.dtype != np.bool_
            or (editable & protected).any()):
        raise ValueError('Invalid aligned supervision or overlapping protected mask.')
    maximum = sample_max(source)
    original = srgb_to_linear(source.astype(np.float32)/maximum)
    desired = srgb_to_linear(target.astype(np.float32)/maximum)
    before, after = original @ LUMA, desired @ LUMA
    valid = editable & ~protected & (before > .003) & (after > .003)
    valid &= (original.max(-1) < .98) & (desired.max(-1) < .98)
    weight = valid.astype(np.float32)
    field = np.log2(np.maximum(after, .001)/np.maximum(before, .001))
    count = cv2.resize(weight, (GRID, GRID), interpolation=cv2.INTER_AREA)
    coarse = cv2.resize(field*weight, (GRID, GRID), interpolation=cv2.INTER_AREA)/np.maximum(count, 1e-8)
    return np.clip(coarse, -LIMIT, LIMIT)[None].astype(np.float32), count[None], valid


def dense_field(coarse, shape):
    if coarse.shape != (1, GRID, GRID) or not np.isfinite(coarse).all() or np.abs(coarse).max() > LIMIT+1e-6:
        raise ValueError('Expected a bounded 1x96x96 exposure map.')
    return cv2.resize(coarse[0], (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)[..., None]
