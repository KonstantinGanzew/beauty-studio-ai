"""Development-only threshold calibration from marked retained pixels; no expert guarantees."""
from fractions import Fraction

import numpy as np

GEOMETRIC_VIEWS = ('identity', 'flip_horizontal', 'rotate90')


def spatial_view(array, name, inverse=False):
    value = np.asarray(array)
    if name not in GEOMETRIC_VIEWS or value.ndim not in (2, 3) or value.shape[0] != value.shape[1]:
        raise ValueError('Expected a square image/map and a registered geometric view.')
    if name == 'identity':
        return value.copy()
    if name == 'flip_horizontal':
        return value[:, ::-1].copy()
    return np.rot90(value, -1 if inverse else 1).copy()


def validate(probability, labels):
    if (probability.dtype != np.float32 or probability.ndim != 2 or probability.shape != labels.shape
            or not np.isfinite(probability).all() or probability.min() < 0 or probability.max() > 1
            or labels.dtype != np.uint8 or not np.isin(labels, (0, 1, 255)).all()):
        raise ValueError('Expected float32 probabilities and partial 0/1/255 labels.')


def _minimum_threshold(negative, rate):
    # Exact integer budget avoids floating-point rounding in floor(rate * count).
    fraction = Fraction(str(rate))
    allowed = len(negative) * fraction.numerator // fraction.denominator
    if allowed >= len(negative):
        return 0.
    critical = np.sort(negative)[-(allowed + 1)]
    if critical == 1:
        return None  # Explicit abstention: even threshold 1 would include too many ties.
    return float(np.nextafter(critical, np.float32(np.inf)))


def calibrate(rows, pooled_max=.02, each_max=.05):
    """Smallest float32 threshold meeting only observed negative-label count limits.

    Callers supply inner-validation rows only. Neither candidate labels nor unknown
    pixels determine the threshold. This is not a statistical out-of-sample bound.
    """
    if not (0 <= pooled_max <= 1 and 0 <= each_max <= 1):
        raise ValueError('False-positive limits must be finite rates in [0,1].')
    negatives = []
    for probability, labels in rows:
        validate(probability, labels)
        negative = probability[labels == 0]
        if not negative.size:
            raise ValueError('Each calibration case needs marked retained pixels.')
        negatives.append(negative)
    if not negatives:
        raise ValueError('At least one calibration case is required.')
    limits = [_minimum_threshold(np.concatenate(negatives), pooled_max)]
    limits.extend(_minimum_threshold(value, each_max) for value in negatives)
    return None if any(value is None for value in limits) else max(limits)


def decisions(probability, threshold):
    if threshold is None:
        return np.zeros(probability.shape, bool)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('Expected a probability threshold or explicit abstention.')
    return probability >= np.float32(threshold)


def summarize(probability, labels, threshold):
    validate(probability, labels)
    selected = decisions(probability, threshold)
    positive, retained, unknown = labels == 1, labels == 0, labels == 255
    p, n = int(positive.sum()), int(retained.sum())
    tp, fp = int(np.count_nonzero(selected & positive)), int(np.count_nonzero(selected & retained))
    return {'candidate_pixels': p, 'retained_pixels': n, 'unknown_pixels': int(unknown.sum()),
            'true_positive': tp, 'false_positive': fp,
            'candidate_recall': tp / p if p else None,
            'retained_false_positive_rate': fp / n if n else None,
            'unknown_prediction_fraction': float(selected[unknown].mean()) if unknown.any() else None}
