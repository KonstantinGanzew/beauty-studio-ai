"""Local research inference for converted eye-opening / iris networks; no retouch."""
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from beautystudio.imaging import as_rgb8
from beautystudio.model_store import digest

SOURCE_HASHES = {
    'eyelid': '79e7b210679ddf7fc8809079ecb28969bdf679fd6fe6c60e6ea5059fd0ddce19',
    'iris': '2ac14fd4a503df0f72cc1f6ed0309cbb6b5de52c3b15b7a6f6b8e777fc6f6e38',
}


class EyeCandidate:
    def __init__(self, directory: Path, device='auto'):
        if device not in ('auto', 'cpu'):
            raise ValueError('Device must be auto or cpu.')
        self.card = json.loads((directory / 'model-card.json').read_text(encoding='utf-8'))
        card = self.card
        self.kind = card.get('kind')
        if (card.get('format_version') != 1 or card.get('architecture') != 'nousias-mobilenetv2-deeplab-v1'
                or self.kind not in SOURCE_HASHES or card.get('source_mat_sha256') != SOURCE_HASHES[self.kind]
                or card.get('input_shape') != [1, 3, 256, 256] or card.get('output_shape') != [1, 2, 256, 256]
                or card.get('foreground_channel') != 0 or card.get('classes_in_source') != ['Iris', 'Background']
                or card.get('production_enabled') is not False):
            raise ValueError('Unsupported research eye model card.')
        if card.get('filename') != 'eye-segmentation.onnx':
            raise ValueError('Unexpected eye model filename.')
        self.path = directory / card['filename']
        if self.path.stat().st_size != card['bytes'] or digest(self.path) != card['sha256']:
            raise ValueError('Eye model checksum mismatch.')
        self.fallback = None
        self.session = self.create_session(device == 'auto')
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (len(inputs) != 1 or inputs[0].name != 'image' or inputs[0].type != 'tensor(float)'
                or inputs[0].shape != [1, 3, 256, 256] or len(outputs) != 1
                or outputs[0].name != 'probabilities' or outputs[0].shape != [1, 2, 256, 256]
                or outputs[0].type != 'tensor(float)'):
            raise ValueError('Eye ONNX contract mismatch.')

    def create_session(self, gpu):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        providers = ['CPUExecutionProvider']
        if gpu and 'DmlExecutionProvider' in ort.get_available_providers():
            providers.insert(0, 'DmlExecutionProvider')
        try:
            return ort.InferenceSession(str(self.path), options, providers=providers)
        except Exception as error:
            if len(providers) == 1:
                raise
            self.fallback = f'Eye model GPU initialization failed: {type(error).__name__}; using CPU.'
            return self.create_session(False)

    def predict_tensor(self, image):
        if (image.shape != (1, 3, 256, 256) or image.dtype != np.float32
                or not np.isfinite(image).all() or image.min() < 0 or image.max() > 255):
            raise ValueError('Expected finite float32 RGB NCHW [0,255], 256x256.')
        try:
            output = self.session.run(['probabilities'], {'image': image})[0]
        except Exception as error:
            if 'DmlExecutionProvider' not in self.session.get_providers():
                raise
            self.fallback = f'Eye model GPU execution failed: {type(error).__name__}; using CPU.'
            self.session = self.create_session(False)
            output = self.session.run(['probabilities'], {'image': image})[0]
        if (output.shape != (1, 2, 256, 256) or not np.isfinite(output).all()
                or output.min() < -1e-6 or output.max() > 1 + 1e-6
                or np.abs(output.sum(1) - 1).max() > 1e-4):
            raise ValueError('Invalid eye probabilities.')
        return output

    def probability(self, source, grayscale=False):
        image = as_rgb8(source)
        if grayscale:
            image = np.repeat(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)[..., None], 3, axis=2)
        # Analysis input only. This deliberately does not claim exact MATLAB
        # imresize equivalence; the original photo is never resampled or retouched.
        image = cv2.resize(image, (256, 256), interpolation=cv2.INTER_CUBIC)
        tensor = np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32)
        return self.predict_tensor(tensor)[0, 0]

    def close(self):
        self.session = None
