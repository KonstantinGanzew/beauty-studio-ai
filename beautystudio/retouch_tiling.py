"""Blend native neural corrections over overlapping patches, preserving RGB8/16."""
import numpy as np

from .imaging import composite, pad_tile, sample_max


def native_retouch(model, source, mask, strength=1., checkpoint=lambda: None, progress=lambda *_: None):
    maximum = sample_max(source)
    if (mask.dtype != np.uint8 or mask.shape != source.shape[:2] or min(mask.shape) < 1
            or mask.size > 60_000_000 or not np.isfinite(strength) or not 0 <= strength <= 1):
        raise ValueError('Expected aligned RGB8/16, an 8-bit mask, strength 0..1 and at most 60 MP.')
    report = {'tile_size': 512, 'stride': 384, 'grid_origin': [-64, -64], 'native_scale': True,
              'strength': float(strength), 'support_pixels': int(np.count_nonzero(mask)),
              'tiles': 0, 'raw_tile_channel_samples_outside_01': 0,
              'overlap_pixels': 0, 'overlap_mean_weighted_std_rgb8': 0.,
              'overlap_max_weighted_std_rgb8': 0., 'outside_mask_preserved_exact': True}
    checkpoint()
    if not mask.any() or strength == 0:
        return source.copy(), source.copy(), report
    height, width = mask.shape
    xs, ys = np.flatnonzero(mask.any(axis=0)), np.flatnonzero(mask.any(axis=1))
    bx0, bx1, by0, by1 = int(xs[0]), int(xs[-1])+1, int(ys[0]), int(ys[-1])+1
    windows = [(x, y) for y in range(-64, height, 384) for x in range(-64, width, 384)
               if mask[max(0, y):min(height, y+512), max(0, x):min(width, x+512)].any()]
    if len(windows) > 256:
        raise ValueError('More than 256 neural patches; select a smaller region for this research run.')
    shape = (by1-by0, bx1-bx0)
    sums = np.zeros((*shape, 3), np.float32)
    squares = np.zeros_like(sums)
    weights = np.zeros(shape, np.float32)
    counts = np.zeros(shape, np.uint8)
    ramp = np.maximum(.05, np.hanning(512)).astype(np.float32)
    window_weight = ramp[:, None]*ramp[None, :]
    for index, (x, y) in enumerate(windows):
        checkpoint()
        tile = pad_tile(source, x, y)
        prediction = model.predict_tile(tile)
        if (not isinstance(prediction, np.ndarray) or prediction.shape != (512, 512, 3)
                or not np.issubdtype(prediction.dtype, np.floating) or not np.isfinite(prediction).all()):
            raise ValueError('Neural predictor returned an invalid normalized RGB patch.')
        report['raw_tile_channel_samples_outside_01'] += int(np.count_nonzero((prediction < 0) | (prediction > 1)))
        correction = np.clip(prediction, 0, 1).astype(np.float32)-tile.astype(np.float32)/maximum
        x0, y0, x1, y1 = max(bx0, x), max(by0, y), min(bx1, x+512), min(by1, y+512)
        local = np.s_[y0-y:y1-y, x0-x:x1-x]
        target = np.s_[y0-by0:y1-by0, x0-bx0:x1-bx0]
        weight = window_weight[local]
        values = correction[local]
        sums[target] += values*weight[..., None]
        squares[target] += values*values*weight[..., None]
        weights[target] += weight
        counts[target] += 1
        progress((index+1)/len(windows), f'Neural retouch patch {index+1}/{len(windows)}')
    effect = source.copy()
    std_sum, std_count, max_std = 0., 0, 0.
    for top in range(0, shape[0], 256):
        checkpoint()
        bottom = min(shape[0], top+256)
        view = np.s_[top:bottom]
        support = mask[by0+top:by0+bottom, bx0:bx1] > 0
        if np.any(weights[view][support] <= 0):
            raise ValueError('Neural patch coverage is incomplete.')
        mean = np.divide(sums[view], weights[view][..., None], out=np.zeros_like(sums[view]), where=weights[view][..., None] > 0)
        second = np.divide(squares[view], weights[view][..., None], out=np.zeros_like(squares[view]), where=weights[view][..., None] > 0)
        overlap = support & (counts[view] > 1)
        if overlap.any():
            std = np.sqrt(np.maximum(second-mean*mean, 0))[overlap]*255
            std_sum += float(std.astype(np.float64).sum())
            std_count += std.size
            max_std = max(max_std, float(std.max()))
        native = source[by0+top:by0+bottom, bx0:bx1]
        values = np.rint(native.astype(np.float32)+mean*maximum).clip(0, maximum).astype(source.dtype)
        effect[by0+top:by0+bottom, bx0:bx1][support] = values[support]
    result = composite(source, effect, mask, strength)
    report.update({'tiles': len(windows), 'support_bounds_xyxy': [bx0, by0, bx1, by1],
                   'accumulator_pixels': int(weights.size), 'overlap_pixels': std_count//3,
                   'overlap_mean_weighted_std_rgb8': std_sum/max(1, std_count),
                   'overlap_max_weighted_std_rgb8': max_std})
    return result, effect, report
