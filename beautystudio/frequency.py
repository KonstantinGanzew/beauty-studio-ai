"""Neural structure/texture decomposition with lossless signed integer residuals."""
import json

import numpy as np
import onnxruntime as ort

from .imaging import pad_tile, sample_max
from .model_store import digest

MODEL_SHA256 = '07abfffeeb3d5c9f72489f976d8f05a97f7a0176398a39c29e128ccc614d8ce2'
MODEL_BYTES = 2876389


class FrequencyModel:
    def __init__(self, directory, device='auto'):
        self.path = directory / 'deepfspis.onnx'
        card = json.loads((directory / 'model-card.json').read_text(encoding='utf-8'))
        if (device not in ('auto', 'cpu') or card.get('architecture') != 'deepfspis-raw-mask-v1'
                or card.get('filename') != self.path.name or card.get('sha256') != MODEL_SHA256
                or card.get('strict_state_entries') != 537 or card.get('production_enabled') is not False
                or self.path.stat().st_size != MODEL_BYTES or digest(self.path) != MODEL_SHA256):
            raise ValueError('Unsupported or altered DeepFSPIS model.')
        self.fallback = None
        self.session = self.create_session(device == 'auto')
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if ({x.name: x.shape for x in inputs} != {'image': [1, 3, 512, 512], 'level': [1]}
                or {x.name: x.shape for x in outputs} != {'base': [1, 3, 512, 512], 'edges': [1, 1, 512, 512]}
                or any(x.type != 'tensor(float)' for x in inputs + outputs)):
            raise ValueError('Unexpected DeepFSPIS tensor contract.')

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
            self.fallback = f'DeepFSPIS GPU initialization failed: {type(error).__name__}; using CPU.'
            return self.create_session(False)

    def predict_tile(self, image, level=.5):
        maximum = sample_max(image)
        if image.shape != (512, 512, 3) or not np.isfinite(level) or not .2 <= level <= 1:
            raise ValueError('Expected native 512x512 RGB tile and structure level 0.2..1.')
        feeds = {'image': np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32) / maximum,
                 'level': np.array([level], np.float32)}
        try:
            base, edges = self.session.run(['base', 'edges'], feeds)
        except Exception as error:
            if 'DmlExecutionProvider' not in self.session.get_providers():
                raise
            self.fallback = f'DeepFSPIS GPU execution failed: {type(error).__name__}; using CPU.'
            self.session = self.create_session(False)
            base, edges = self.session.run(['base', 'edges'], feeds)
        if (base.shape != (1, 3, 512, 512) or edges.shape != (1, 1, 512, 512)
                or not np.isfinite(base).all() or not np.isfinite(edges).all()
                or edges.min() < 0 or edges.max() > 1):
            raise ValueError('Invalid neural structure/edge output.')
        return base[0].transpose(1, 2, 0), edges[0, 0]

    def close(self):
        self.session = None


def structure_base(model, source, mask, level=.5, checkpoint=lambda: None, progress=lambda *_: None):
    maximum = sample_max(source)
    if (mask.dtype != np.uint8 or mask.shape != source.shape[:2] or min(mask.shape) < 1
            or mask.size > 60_000_000 or not np.isfinite(level) or not .2 <= level <= 1):
        raise ValueError('Expected aligned 8-bit support mask and RGB8/16 up to 60 MP.')
    height, width = mask.shape
    windows = [(x, y) for y in range(-64, height, 384) for x in range(-64, width, 384)
               if mask[max(0, y):min(height, y+512), max(0, x):min(width, x+512)].any()]
    if len(windows) > 256:
        raise ValueError('More than 256 structure tiles; split the photograph into regions.')
    total = np.zeros(source.shape, np.float32)
    weights = np.zeros(mask.shape, np.float32)
    ramp = np.maximum(.05, np.hanning(512)).astype(np.float32)
    weight = ramp[:, None] * ramp[None, :]
    outside_range = 0
    for index, (x, y) in enumerate(windows):
        checkpoint()
        predicted, _ = model.predict_tile(pad_tile(source, x, y), level)
        outside_range += int(np.count_nonzero((predicted < 0) | (predicted > 1)))
        x0, y0, x1, y1 = max(0, x), max(0, y), min(width, x+512), min(height, y+512)
        local = np.s_[y0-y:y1-y, x0-x:x1-x]
        total[y0:y1, x0:x1] += predicted[local] * weight[local][..., None]
        weights[y0:y1, x0:x1] += weight[local]
        progress((index+1)/len(windows), f'Neural structure tile {index+1}/{len(windows)}')
    output = source.copy()
    for y in range(0, height, 256):
        checkpoint()
        area = np.s_[y:y+256]
        np.divide(total[area], weights[area][..., None], out=total[area], where=weights[area][..., None] > 0)
        blend = mask[area].astype(np.float32)[..., None] / 255
        values = source[area].astype(np.float32) * (1-blend) + np.clip(total[area], 0, 1) * maximum * blend
        output[area] = np.rint(values).clip(0, maximum).astype(source.dtype)
        output[area][mask[area] == 0] = source[area][mask[area] == 0]
    return output, {'tiles': len(windows), 'level': level, 'tile_size': 512, 'stride': 384,
                    'raw_tile_channel_samples_outside_01': outside_range,
                    'native_scale': True, 'outside_mask_preserved_exact': True,
                    'model_sha256': MODEL_SHA256, 'providers': model.session.get_providers(), 'fallback': model.fallback}


def split_residual(source, base):
    sample_max(source)
    if source.shape != base.shape or source.dtype != base.dtype:
        raise ValueError('Source/base must have identical RGB dimensions and integer depth.')
    positive, negative = np.empty_like(source), np.empty_like(source)
    for y in range(0, source.shape[0], 256):
        difference = source[y:y+256].astype(np.int32) - base[y:y+256].astype(np.int32)
        positive[y:y+256] = np.maximum(difference, 0).astype(source.dtype)
        negative[y:y+256] = np.maximum(-difference, 0).astype(source.dtype)
    return positive, negative


def reconstruct(base, positive, negative):
    maximum = sample_max(base)
    if any(value.shape != base.shape or value.dtype != base.dtype for value in (positive, negative)):
        raise ValueError('All three layers must share RGB dimensions and integer depth.')
    result = np.empty_like(base)
    for y in range(0, base.shape[0], 256):
        values = base[y:y+256].astype(np.int32) + positive[y:y+256].astype(np.int32)
        if np.any(values > maximum):
            raise ValueError('Positive residual would clip before subtraction.')
        values -= negative[y:y+256].astype(np.int32)
        if np.any(values < 0):
            raise ValueError('Negative residual would clip the reconstruction.')
        result[y:y+256] = values.astype(base.dtype)
    return result
