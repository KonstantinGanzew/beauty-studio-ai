"""Experimental exposure/chromatic projections of a neural skin blend map.

No photograph is replaced or spatially filtered during rendering. Only learned
correction fields are pooled and interpolated. This is not the upstream operator.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from beautystudio.photometric import LUMA, srgb_to_linear

LIMITS = {"dodge_burn": .5, "skin_tone": .15}
CHANNELS = {"dodge_burn": 1, "skin_tone": 2}


@dataclass
class BlendRegion:
    bounds: tuple[int, int, int, int]
    fields: dict
    report: dict


def project_fields(analysis, blend, editable):
    if (analysis.shape != (512, 512, 3) or blend.shape != analysis.shape
            or not np.isfinite(analysis).all() or not np.isfinite(blend).all()
            or analysis.min() < 0 or analysis.max() > 1 or blend.min() < 0 or blend.max() > 1
            or editable.ndim != 2 or editable.dtype != np.bool_ or min(editable.shape) < 1):
        raise ValueError("Invalid blend projection input.")
    predicted = (1 - 2 * blend) * analysis**2 + 2 * blend * analysis
    source, target = srgb_to_linear(analysis), srgb_to_linear(np.clip(predicted, 0, 1))
    gains = np.log2((target + 1e-6) / (source + 1e-6))
    light = np.log2(((target * LUMA).sum(-1, keepdims=True) + 1e-6)
                   / ((source * LUMA).sum(-1, keepdims=True) + 1e-6))
    raw = {"dodge_burn": light, "skin_tone": gains[..., [0, 2]] - gains[..., 1:2]}
    weights = cv2.resize(editable.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)[..., None]
    fields, record = {}, {}
    for module, values in raw.items():
        coarse = values.reshape(64, 8, 64, 8, CHANNELS[module]).mean(axis=(1, 3))
        center = (coarse * weights).sum((0, 1)) / max(float(weights.sum()), 1e-8)
        fields[module] = np.clip(coarse - center, -LIMITS[module], LIMITS[module]).astype(np.float32)
        if not editable.any():
            fields[module].fill(0)
        record[module] = {"removed_mean_stops": center.tolist(), "limit_stops": LIMITS[module]}
    return fields, record


def crop_boxes(shape, regions):
    height, width = shape
    boxes = []
    for region in regions:
        bounds = np.asarray(region["bounds_xyxy"], dtype=np.float64)
        if bounds.shape != (4,) or not np.isfinite(bounds).all():
            raise ValueError("Invalid face bounds.")
        x0, y0, x1, y1 = bounds
        if min(x1 - x0, y1 - y0) < 100:
            continue
        half = max(x1 - x0, y1 - y0) * .75
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        left, top = max(0, int(np.floor(cx - half))), max(0, int(np.floor(cy - half)))
        right, bottom = min(width, int(np.ceil(cx + half))), min(height, int(np.ceil(cy + half)))
        if right > left and bottom > top:
            boxes.append((left, top, right, bottom))
    return list(dict.fromkeys(boxes))


def predict_regions(candidate, source, editable, face_regions, checkpoint=lambda: None):
    if (source.dtype != np.uint8 or source.ndim != 3 or source.shape[-1] != 3
            or editable.shape != source.shape[:2] or editable.dtype != np.bool_):
        raise ValueError("Expected aligned RGB8 and an editable mask.")
    result = []
    for bounds in crop_boxes(source.shape[:2], face_regions):
        checkpoint()
        left, top, right, bottom = bounds
        mask = editable[top:bottom, left:right]
        if mask.sum() < 64:
            continue
        analysis, blend = candidate.predict(source[top:bottom, left:right])
        fields, report = project_fields(analysis, blend, mask)
        result.append(BlendRegion(bounds, fields, report))
    return result


def taper(height, width):
    ramps = []
    for size in (height, width):
        coordinates = np.arange(size, dtype=np.float32)
        distance = np.minimum(coordinates, size - 1 - coordinates) / max(size * .1, 1)
        distance = np.clip(distance, 0, 1)
        ramps.append(distance**2 * (3 - 2 * distance))
    return ramps[0][:, None] * ramps[1][None, :]


def expand_regions(regions, shape, module):
    if (module not in CHANNELS or len(shape) != 2 or min(shape) < 1
            or shape[0] * shape[1] > 60_000_000):
        raise ValueError("Invalid projection geometry or module.")
    output = np.zeros((*shape, CHANNELS[module]), dtype=np.float32)
    total = np.zeros(shape, dtype=np.float32)
    coverage = np.zeros(shape, dtype=np.float32)
    for region in regions:
        left, top, right, bottom = region.bounds
        if (any(type(value) is not int for value in region.bounds)
                or not (0 <= left < right <= shape[1] and 0 <= top < bottom <= shape[0])):
            raise ValueError("Projection region outside source image.")
        fields = region.fields[module]
        if (fields.shape != (64, 64, CHANNELS[module]) or not np.isfinite(fields).all()
                or np.abs(fields).max() > LIMITS[module] + 1e-6):
            raise ValueError("Invalid coarse projection field.")
        height, width = bottom - top, right - left
        native = cv2.resize(fields, (width, height), interpolation=cv2.INTER_LINEAR)
        if native.ndim == 2:
            native = native[..., None]
        window = taper(height, width)
        area = np.s_[top:bottom, left:right]
        output[area] += native * window[..., None]
        total[area] += window
        np.maximum(coverage[area], window, out=coverage[area])
    # Average overlapping predictions, then taper by maximum coverage. Duplicating
    # a region cannot amplify an effect, including near its boundary.
    for y in range(0, shape[0], 256):
        band = np.s_[y:y + 256]
        output[band] /= np.maximum(total[band, ..., None], 1e-8)
        output[band] *= coverage[band, ..., None]
    return output, coverage > 0
