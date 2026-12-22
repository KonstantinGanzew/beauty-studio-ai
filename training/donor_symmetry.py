"""Exact pixel permutations for a fixed eight-orientation donor-score average."""
import numpy as np

ORIENTATIONS = tuple((flip, turns) for flip in (False, True) for turns in range(4))


def transform(values, orientation):
    if (not isinstance(orientation, (int, np.integer)) or isinstance(orientation, bool)
            or not 0 <= orientation < 8 or values.ndim < 2 or values.shape[-2] != values.shape[-1]):
        raise ValueError("A square spatial array and orientation index 0..7 are required.")
    flip, turns = ORIENTATIONS[orientation]
    view = values[..., ::-1] if flip else values
    return np.array(np.rot90(view, turns, axes=(-2, -1)), copy=True, order="C")


def orbit_scores(predict, candidates):
    if candidates.dtype != np.uint8 or candidates.ndim != 4 or candidates.shape[1:] != (9, 48, 48) or not len(candidates):
        raise ValueError("Nonempty uint8 N,9,48,48 donor inputs are required.")
    blocks = []
    for orientation in range(8):
        scores = np.asarray(predict(transform(candidates, orientation)))
        if scores.shape != (len(candidates),) or scores.dtype.kind != "f" or not np.isfinite(scores).all():
            raise ValueError("Predictor must return one finite floating-point score per candidate.")
        blocks.append(scores)
    return np.stack(blocks, axis=1)


def mean_logits(scores):
    if scores.ndim != 2 or scores.shape[1] != 8 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("A nonempty finite N,8 score matrix is required.")
    return np.mean(scores, axis=1, dtype=np.float64)
