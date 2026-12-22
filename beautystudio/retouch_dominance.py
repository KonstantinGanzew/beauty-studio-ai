"""Experimental scale fusion that retains a stronger native coarse correction."""
import cv2
import numpy as np

from .imaging import composite, sample_max


def dominant_corrections(source, native_effect, context_effect, mask, strength=1., gate_low=1., gate_high=4.):
    maximum = sample_max(source)
    if (native_effect.shape != source.shape or context_effect.shape != source.shape
            or native_effect.dtype != source.dtype or context_effect.dtype != source.dtype
            or mask.shape != source.shape[:2] or mask.dtype != np.uint8 or min(mask.shape) < 1 or mask.size > 16_000_000
            or not np.isfinite([strength, gate_low, gate_high]).all()
            or not 0 <= strength <= 1 or not 0 <= gate_low < gate_high):
        raise ValueError('Expected aligned RGB8/16 effects, an 8-bit mask, strength 0..1 and ordered finite gate levels.')
    native = (native_effect.astype(np.float32)-source)/maximum
    context = (context_effect.astype(np.float32)-source)/maximum
    native_coarse = cv2.resize(native, (512, 512), interpolation=cv2.INTER_AREA)
    native_coarse = cv2.resize(native_coarse, (source.shape[1], source.shape[0]), interpolation=cv2.INTER_CUBIC)
    context_amplitude = np.max(np.abs(context), axis=2)*255
    native_amplitude = np.max(np.abs(native_coarse), axis=2)*255
    amplitude_gate = np.clip((context_amplitude-gate_low)/(gate_high-gate_low), 0, 1)
    dominance = np.clip((context_amplitude-native_amplitude)/2, 0, 1)
    gate = amplitude_gate*dominance
    correction = native+gate[..., None]*(context-native_coarse)
    effect = source.copy()
    for top in range(0, source.shape[0], 256):
        band = source[top:top+256]
        values = np.rint(band.astype(np.float32)+correction[top:top+256]*maximum).clip(0, maximum).astype(source.dtype)
        support = mask[top:top+256] > 0
        effect[top:top+256][support] = values[support]
    return composite(source, effect, mask, strength), effect, {
        'method': 'dominant-neural-scale-fusion-v1', 'gate_low_rgb8': gate_low, 'gate_high_rgb8': gate_high,
        'dominance_ramp_rgb8': 2., 'context_gate_pixels': int(np.count_nonzero((mask > 0) & (gate > 0))),
        'source_rgb_resampled_for_output': False, 'strength': float(strength),
        'limitation': 'Correction amplitude is not defect confidence; this heuristic needs independent quality evaluation.'}
