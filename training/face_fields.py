"""Map learned whole-face correction fields to native RGB8/16 coordinates.

Only analysis crops and correction fields are resized. Rendering always starts
from the original photograph; this adapter is not a production quality approval.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from beautystudio.imaging import as_rgb8
from beautystudio.photometric import CHANNELS


@dataclass
class FaceField:
    bounds: tuple[int, int, int, int]
    padded_side: int
    coarse: np.ndarray


def face_boxes(shape, regions):
    height, width = shape
    result = []
    for region in regions:
        values = np.asarray(region['bounds_xyxy'], dtype=np.float64)
        if values.shape != (4,) or not np.isfinite(values).all():
            raise ValueError('Invalid face bounds.')
        x0, y0, x1, y1 = values
        if x1 <= x0 or y1 <= y0:
            raise ValueError('Reversed face bounds.')
        x0, x1 = np.clip([x0, x1], 0, width)
        y0, y1 = np.clip([y0, y1], 0, height)
        if min(x1 - x0, y1 - y0) < 128:
            continue
        side = int(np.ceil(max(x1 - x0, y1 - y0) * 1.25))
        left, top = max(0, int((x0 + x1 - side) // 2)), max(0, int((y0 + y1 - side) // 2))
        right, bottom = min(width, left + side), min(height, top + side)
        if max(right - left, bottom - top) ** 2 > 60_000_000:
            raise ValueError('Padded face crop exceeds 60 MP; use a tighter reviewed crop.')
        result.append((left, top, right, bottom))
    return list(dict.fromkeys(result))


def predict_face_fields(candidate, source, editable, protected, regions, checkpoint=lambda: None):
    shape = source.shape[:2]
    if (source.dtype not in (np.uint8, np.uint16) or source.ndim != 3 or source.shape[-1] != 3
            or min(shape) < 1 or shape[0] * shape[1] > 60_000_000
            or editable.shape != shape or protected.shape != shape
            or editable.dtype != np.bool_ or protected.dtype != np.bool_
            or candidate.module not in ('skin_tone', 'dodge_burn')
            or not 32 <= candidate.tile <= 512 or candidate.tile % 8
            or not np.isfinite(candidate.limit) or not 0 < candidate.limit <= 1):
        raise ValueError('Expected aligned RGB8/RGB16, boolean masks and a color/exposure field model.')
    support = editable & ~protected
    predictions = []
    for bounds in face_boxes(shape, regions):
        checkpoint()
        left, top, right, bottom = bounds
        mask = support[top:bottom, left:right]
        if mask.sum() < 64:
            continue
        rgb = as_rgb8(source[top:bottom, left:right])
        side = max(mask.shape)
        canvas = np.zeros((side, side, 3), np.uint8)
        canvas[:rgb.shape[0], :rgb.shape[1]] = rgb
        weights = np.zeros((side, side), np.uint8)
        weights[:mask.shape[0], :mask.shape[1]] = mask
        analysis = cv2.resize(canvas, (candidate.tile, candidate.tile),
                              interpolation=cv2.INTER_AREA if side >= candidate.tile else cv2.INTER_LINEAR)
        analysis_mask = cv2.resize(weights, (candidate.tile, candidate.tile), interpolation=cv2.INTER_NEAREST)
        inputs = np.concatenate((analysis.astype(np.float32) / 255, analysis_mask[..., None]), axis=-1)
        fields = candidate.predict(np.ascontiguousarray(inputs.transpose(2, 0, 1)[None]))
        expected = (1, CHANNELS[candidate.module], candidate.tile // 8, candidate.tile // 8)
        if fields.shape != expected or not np.isfinite(fields).all() or np.abs(fields).max() > candidate.limit + 1e-6:
            raise ValueError('Invalid bounded face-field prediction.')
        predictions.append(FaceField(bounds, side, fields[0].transpose(1, 2, 0).astype(np.float32)))
    if not predictions:
        raise ValueError('No sufficiently large face with editable skin; no face correction produced.')
    output = np.zeros((*shape, CHANNELS[candidate.module]), np.float32)
    total, coverage = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    for prediction in predictions:
        left, top, right, bottom = prediction.bounds
        height, width = bottom - top, right - left
        grid = prediction.coarse.shape[0]
        xs = (np.arange(width, dtype=np.float32) + .5) * grid / prediction.padded_side - .5

        def ramp(length):
            points = np.arange(length, dtype=np.float32)
            distance = np.clip(np.minimum(points, length - 1 - points) / max(length * .1, 1), 0, 1)
            return distance * distance * (3 - 2 * distance)

        wx, wy = ramp(width), ramp(height)
        for offset in range(0, height, 128):
            checkpoint()
            ys = (np.arange(offset, min(offset + 128, height), dtype=np.float32) + .5) * grid / prediction.padded_side - .5
            mx, my = np.meshgrid(xs, ys)
            dense = cv2.remap(prediction.coarse, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            if dense.ndim == 2:
                dense = dense[..., None]
            weight = wy[offset:offset + len(ys), None] * wx[None]
            area = np.s_[top + offset:top + offset + len(ys), left:right]
            output[area] += dense * weight[..., None]
            total[area] += weight
            np.maximum(coverage[area], weight, out=coverage[area])
    for y in range(0, shape[0], 128):
        checkpoint()
        band = np.s_[y:y + 128]
        output[band] /= np.maximum(total[band, ..., None], 1e-8)
        output[band] *= coverage[band, ..., None]
        output[band][~support[band]] = 0
    mask = support & (coverage > 0)
    report = {'protocol': 'face-context-fields-v1', 'faces': len(predictions), 'analysis_size': candidate.tile,
              'context_scale': 1.25, 'field_limit_stops': candidate.limit, 'source_resampled_for_rendering': False,
              'body_correction_supported': False,
              'regions': [{'bounds_xyxy': list(p.bounds), 'padded_side': p.padded_side} for p in predictions],
              'limitations': ['Landmark boxes differ from published segmentation boxes used for training crops.',
                              'Face detection, masks, and learned correction fields require independent quality validation.']}
    return output, mask, report
