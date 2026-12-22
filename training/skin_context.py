"""Native detector context, with explicit real-image versus crop-reflection controls."""
import numpy as np

VARIANTS = {'crop': ('source', 0), 'reflect64': ('reflect', 64), 'source64': ('source', 64),
            'reflect192': ('reflect', 192), 'source192': ('source', 192)}


def reflected_indices(start, count, length):
    position = np.arange(start, start + count, dtype=np.int64)
    phase = position % (2 * (length - 1))
    return np.minimum(phase, 2 * (length - 1) - phase)


def context_window(full, origin, mode, halo):
    if (not isinstance(full, np.ndarray) or full.dtype != np.uint8 or full.ndim != 3
            or full.shape[2] != 3 or min(full.shape[:2]) < 384 or len(origin) != 2
            or any(type(value) is not int or value < 0 for value in origin)
            or type(halo) is not int or halo not in (0, 64, 192) or mode not in ('source', 'reflect')):
        raise ValueError('Expected native RGB8, an in-bounds 384px crop and a fixed aligned halo.')
    x, y = origin
    if x + 384 > full.shape[1] or y + 384 > full.shape[0]:
        raise ValueError('The annotated crop extends outside the original source.')
    crop = full[y:y + 384, x:x + 384]
    if mode == 'reflect':
        result = np.pad(crop, ((halo, halo), (halo, halo), (0, 0)), mode='reflect')
        real_pixels = 384 * 384
    else:
        size = 384 + 2 * halo
        xx = reflected_indices(x - halo, size, full.shape[1])
        yy = reflected_indices(y - halo, size, full.shape[0])
        result = full[yy[:, None], xx[None, :]].copy()
        real_width = min(full.shape[1], x + 384 + halo) - max(0, x - halo)
        real_height = min(full.shape[0], y + 384 + halo) - max(0, y - halo)
        real_pixels = real_width * real_height
    if not np.array_equal(result[halo:halo + 384, halo:halo + 384], crop):
        raise ValueError('Context extraction changed native annotated pixels.')
    return np.ascontiguousarray(result), {'mode': mode, 'halo': halo, 'input_size': 384 + 2 * halo,
                                         'real_source_pixels': real_pixels,
                                         'reflected_pixels': int(result.shape[0] * result.shape[1] - real_pixels)}


def label_bands(labels):
    if labels.shape != (384, 384) or labels.dtype != np.uint8 or not np.isin(labels, (0, 1, 255)).all():
        raise ValueError('Expected sparse 384px candidate/retain/unknown labels.')
    yy, xx = np.indices(labels.shape)
    edge = np.minimum.reduce((xx, yy, 383 - xx, 383 - yy)) < 64
    return {'all': labels, 'edge64': np.where(edge, labels, 255).astype(np.uint8),
            'interior': np.where(~edge, labels, 255).astype(np.uint8)}
