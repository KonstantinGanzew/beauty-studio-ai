"""Independent full-strength learned-mask blend for research, without texture filtering.

At full acne/spot strengths and zero texture recovery, the publisher's documented
composition reduces to a maximum over the three learned masks. This elementary
alpha blend does not reproduce its ROI preparation, cascade or texture recovery.
"""
import numpy as np


def blend(source, prediction, support, strength=1.0):
    if (source.dtype != np.uint8 or source.ndim != 3 or source.shape[2] != 3
            or prediction.dtype != np.float32 or prediction.shape != (*source.shape[:2], 6)
            or support.dtype != np.bool_ or support.shape != source.shape[:2]
            or not np.isfinite(prediction).all() or not np.isfinite(strength) or not 0 <= strength <= 1):
        raise ValueError("Expected aligned RGB8, finite six-channel float32 prediction and boolean support.")
    alpha = np.clip(prediction[..., 3:], 0, 1).max(axis=2) * np.float32(strength)
    alpha[(~support) | (alpha <= 1e-4)] = 0
    original = source.astype(np.float32) / 255
    endpoint = np.clip(prediction[..., :3], 0, 1)
    result = np.rint(np.clip(original + (endpoint - original) * alpha[..., None], 0, 1) * 255).astype(np.uint8)
    result[alpha == 0] = source[alpha == 0]
    return result, alpha
