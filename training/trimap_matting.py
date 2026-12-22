"""Native-scale neural alpha refinement; no RGB smoothing or hair-removal decision.

Published ViTMatte / Xenova ONNX weights, not a local reimplementation of the network.
Code upstream: Hust Vision Lab, MIT. Publisher's weight card: Apache-2.0.
"""
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from beautystudio.imaging import as_rgb8, sample_max
from beautystudio.model_store import digest

MODEL_SHA256 = 'bf28d2e0be2c073286e88d60ad649d7123da2749a2d99133fd1098d5887e0225'
MODEL_BYTES = 103885865


def validate_trimap(trimap, shape):
    if (trimap.dtype != np.uint8 or trimap.shape != shape or trimap.ndim != 2
            or min(shape) < 1 or trimap.size > 12_000_000
            or not np.isin(trimap, [0, 128, 255]).all()):
        raise ValueError('Expected aligned uint8 trimap with values 0/128/255, at most 12 MP per region.')


def make_trimap(alpha, radius=32):
    if (alpha.ndim != 2 or not 1 <= radius <= 128 or not np.isfinite(alpha).all()
            or alpha.size > 12_000_000 or min(alpha.shape) < 1 or alpha.min() < 0 or alpha.max() > 1):
        raise ValueError('Invalid native alpha or trimap context radius.')
    background = cv2.distanceTransform((alpha <= .02).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) > radius
    foreground = cv2.distanceTransform((alpha >= .98).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) > radius
    if not background.any() or not foreground.any():
        raise ValueError('Coarse alpha has no reliable foreground/background; provide a reviewed trimap.')
    trimap = np.full(alpha.shape, 128, np.uint8)
    trimap[background], trimap[foreground] = 0, 255
    return trimap


def prepare_tensor(rgb, trimap):
    image = as_rgb8(rgb)
    validate_trimap(trimap, image.shape[:2])
    h, w = trimap.shape
    if max(h, w) > 768:
        raise ValueError('Use native tiles of at most 768 pixels; do not resize away strands.')
    values = np.empty((1, 4, h, w), np.float32)
    values[0, :3] = (image.transpose(2, 0, 1).astype(np.float32) / np.float32(255) - np.float32(.5)) / np.float32(.5)
    values[0, 3] = trimap.astype(np.float32) / np.float32(255)
    # Match the published processor: concatenate normalized RGB / rescaled trimap,
    # then zero-pad the bottom/right to multiples of 32. No spatial resize.
    return np.ascontiguousarray(np.pad(values, ((0, 0), (0, 0), (0, (-h) % 32), (0, (-w) % 32))))


class TrimapMatte:
    def __init__(self, path: Path, device='auto'):
        if device not in ('auto', 'cpu'):
            raise ValueError('Device must be auto or cpu.')
        if path.stat().st_size != MODEL_BYTES or digest(path) != MODEL_SHA256:
            raise ValueError('Only the pinned ViTMatte ONNX export is supported.')
        self.path, self.fallback = path, None
        self.session = self.create_session(device == 'auto')
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        dynamic = ['batch_size', 'num_channels', 'height', 'width']
        if (len(inputs) != 1 or inputs[0].name != 'pixel_values' or inputs[0].type != 'tensor(float)'
                or inputs[0].shape != dynamic or len(outputs) != 1 or outputs[0].name != 'alphas'
                or outputs[0].shape != dynamic or outputs[0].type != 'tensor(float)'):
            raise ValueError('Unexpected ViTMatte graph contract.')

    def create_session(self, gpu):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.enable_mem_pattern = False
        providers = ['CPUExecutionProvider']
        if gpu and 'DmlExecutionProvider' in ort.get_available_providers():
            providers.insert(0, 'DmlExecutionProvider')
        try:
            return ort.InferenceSession(str(self.path), options, providers=providers)
        except Exception as error:
            if len(providers) == 1:
                raise
            self.fallback = f'ViTMatte GPU initialization failed: {type(error).__name__}; using CPU.'
            return self.create_session(False)

    def predict_tensor(self, tensor):
        if (tensor.ndim != 4 or tensor.shape[:2] != (1, 4) or tensor.dtype != np.float32
                or any(size % 32 or not 32 <= size <= 768 for size in tensor.shape[2:])
                or not np.isfinite(tensor).all() or tensor[:, :3].min() < -1 or tensor[:, :3].max() > 1
                or not np.isin(tensor[:, 3], np.array([0, 128 / 255, 1], np.float32)).all()):
            raise ValueError('Expected finite padded native RGB/trimap NCHW tensor.')
        try:
            result = self.session.run(['alphas'], {'pixel_values': tensor})[0]
        except Exception as error:
            if 'DmlExecutionProvider' not in self.session.get_providers():
                raise
            self.fallback = f'ViTMatte GPU execution failed: {type(error).__name__}; using CPU.'
            self.session = self.create_session(False)
            result = self.session.run(['alphas'], {'pixel_values': tensor})[0]
        if (result.shape != (1, 1, *tensor.shape[2:]) or result.dtype != np.float32 or not np.isfinite(result).all()
                or result.min() < -1e-5 or result.max() > 1 + 1e-5):
            raise ValueError('Invalid ViTMatte alpha output.')
        return np.clip(result, 0, 1)

    def predict(self, rgb, trimap):
        values = self.predict_tensor(prepare_tensor(rgb, trimap))[0, 0]
        return values[:trimap.shape[0], :trimap.shape[1]].copy()

    def close(self):
        self.session = None


def positions(length, tile, stride):
    last = max(0, length - tile)
    return sorted(set([*range(0, last + 1, stride), last]))


def compositing_selection(alpha, repair_mask):
    """Keep LaMa's context hole separate from pixels allowed to change in the result."""
    if (alpha.ndim != 2 or alpha.shape != repair_mask.shape or not np.isfinite(alpha).all()
            or alpha.min() < 0 or alpha.max() > 1 or repair_mask.dtype != np.uint8
            or not np.isin(repair_mask, [0, 255]).all()):
        raise ValueError('Expected aligned alpha and binary repair mask.')
    return ((repair_mask > 0) & (alpha >= .02)).astype(np.uint8) * 255


def peripheral_proposals(alpha, hair_probability, trimap):
    """Geometry-based proposals from neural alpha, not learned flyaway semantics.

    Exterior-only: a thick core and its context are retained. Intentional curls may
    still be proposed, so this output is only for explicit review/experiments.
    """
    validate_trimap(trimap, alpha.shape)
    for probability in (alpha, hair_probability):
        if (probability.shape != trimap.shape or not np.isfinite(probability).all()
                or probability.min() < 0 or probability.max() > 1):
            raise ValueError('Expected aligned finite alpha/hair probabilities.')
    foreground = (alpha >= .5).astype(np.uint8)
    core = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    if not core.any():
        return np.zeros(trimap.shape, np.uint8), {'components': 0, 'pixels': 0, 'reason': 'No thick foreground core.'}
    protected = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > 0
    seed = ((alpha >= .25) & (hair_probability >= .15) & ~protected & (trimap == 128)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(seed, connectivity=8)
    accepted = [i for i in range(1, count) if 4 <= stats[i, cv2.CC_STAT_AREA] <= 2048]
    mask = np.isin(labels, accepted).astype(np.uint8)
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    mask[(trimap != 128) | protected] = 0
    report = {'components': len(accepted), 'pixels': int(np.count_nonzero(mask)),
              'alpha_threshold': .25, 'hair_threshold': .15, 'core_opening_diameter': 25,
              'core_protection_radius': 8, 'mask_dilation_radius': 3, 'component_area_range': [4, 2048],
              'review_required': True, 'learned_stray_hair_classifier': False,
              'limitation': 'May include intentional curls or background mistakes; no semantic decision to remove hair.'}
    return mask * 255, report


def refine_native(model, rgb, trimap, tile=768, overlap=192, checkpoint=lambda: None):
    sample_max(rgb)
    validate_trimap(trimap, rgb.shape[:2])
    if tile not in (256, 512, 768) or not 32 <= overlap <= tile // 2:
        raise ValueError('Unsupported native tiling configuration.')
    windows = [(y, x) for y in positions(trimap.shape[0], tile, tile - overlap)
               for x in positions(trimap.shape[1], tile, tile - overlap)
               if np.any(trimap[y:y+tile, x:x+tile] == 128)]
    if len(windows) > 64:
        raise ValueError('More than 64 unknown-region tiles; use a smaller native region.')
    total, weights = np.zeros(trimap.shape, np.float32), np.zeros(trimap.shape, np.float32)
    for y, x in windows:
        checkpoint()
        local = trimap[y:y+tile, x:x+tile]
        prediction = model.predict(rgb[y:y+tile, x:x+tile], local)
        if prediction.shape != local.shape or not np.isfinite(prediction).all() or prediction.min() < 0 or prediction.max() > 1:
            raise ValueError('Invalid native tile alpha.')
        h, w = local.shape
        ramp_y = np.maximum(.05, np.hanning(h)).astype(np.float32)
        ramp_x = np.maximum(.05, np.hanning(w)).astype(np.float32)
        weight = ramp_y[:, None] * ramp_x[None, :] * (local == 128)
        total[y:y+h, x:x+w] += prediction * weight
        weights[y:y+h, x:x+w] += weight
    checkpoint()
    unknown = trimap == 128
    if np.any(weights[unknown] <= 0):
        raise ValueError('Uncovered unknown trimap pixels.')
    np.divide(total, weights, out=total, where=weights > 0)
    total[trimap == 0], total[trimap == 255] = 0, 1
    return np.clip(total, 0, 1), {'tiles': len(windows), 'tile': tile, 'overlap': overlap,
                               'unknown_pixels': int(unknown.sum()), 'known_trimap_preserved_exact': True,
                               'native_scale': True, 'rgb_processing_performed': False}
