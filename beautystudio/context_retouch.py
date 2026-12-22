"""Experimental neural face-context correction applied to original-resolution pixels."""
import cv2
import numpy as np

from .imaging import composite, sample_max


def context_retouch(model, source, mask, strength=1., checkpoint=lambda: None):
    maximum = sample_max(source)
    if (mask.dtype != np.uint8 or mask.shape != source.shape[:2] or min(mask.shape) < 1
            or mask.size > 16_000_000 or not np.isfinite(strength) or not 0 <= strength <= 1):
        raise ValueError('Expected aligned RGB8/16 face crop, an 8-bit mask, strength 0..1 and at most 16 MP.')
    checkpoint()
    report = {'method': 'face-context-residual-v1', 'inference_size_wh': [512, 512],
              'source_shape': list(source.shape), 'strength': float(strength),
              'source_rgb_resampled_for_output': False, 'model_calls': 0,
              'support_pixels': int(np.count_nonzero(mask)), 'production_enabled': False}
    if strength == 0 or not mask.any():
        return source.copy(), source.copy(), report
    # Resampling is an inference input transform. Only the predicted residual is
    # expanded back; original-resolution RGB is never replaced with an enlargement.
    context = cv2.resize(source, (512, 512), interpolation=cv2.INTER_AREA)
    prediction = model.predict_tile(context)
    if (not isinstance(prediction, np.ndarray) or prediction.shape != (512, 512, 3)
            or not np.issubdtype(prediction.dtype, np.floating) or not np.isfinite(prediction).all()):
        raise ValueError('Invalid normalized context prediction.')
    delta = np.clip(prediction, 0, 1).astype(np.float32)-context.astype(np.float32)/maximum
    delta = cv2.resize(delta, (source.shape[1], source.shape[0]), interpolation=cv2.INTER_CUBIC)
    effect = source.copy()
    for top in range(0, source.shape[0], 256):
        checkpoint()
        band = source[top:top+256]
        values = np.rint(band.astype(np.float32)+delta[top:top+256]*maximum).clip(0, maximum).astype(source.dtype)
        support = mask[top:top+256] > 0
        effect[top:top+256][support] = values[support]
    result = composite(source, effect, mask, strength)
    report.update({'model_calls': 1, 'raw_channel_samples_outside_01': int(np.count_nonzero((prediction < 0) | (prediction > 1)))})
    return result, effect, report
