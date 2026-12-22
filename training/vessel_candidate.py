"""Strict ONNX execution of the partial-label vessel research model; no RGB edits."""
import json

import numpy as np

from beautystudio.model_store import digest
from .eye_candidate import EyeCandidate


class VesselCandidate:
    def __init__(self, directory, device='auto'):
        if device not in ('auto', 'cpu'):
            raise ValueError('Device must be auto or cpu.')
        self.card = json.loads((directory / 'model-card.json').read_text(encoding='utf-8'))
        card = self.card
        if (card.get('format_version') != 1 or card.get('architecture') not in
                ('partial-vessel-dilated-cnn-v1', 'partial-vessel-contrast-cnn-v2')
                or card.get('input_shape') != [1, 3, 256, 256] or card.get('output_shape') != [1, 1, 256, 256]
                or card.get('input_range') != [-1, 1] or card.get('production_enabled') is not False
                or card.get('expert_verified') is not False or card.get('filename') != 'vessels.onnx'):
            raise ValueError('Unsupported partial-label vessel research card.')
        self.kind, self.fallback = 'partial-vessel', None
        self.path = directory / card['filename']
        if self.path.stat().st_size != card['bytes'] or digest(self.path) != card['sha256']:
            raise ValueError('Vessel model checksum mismatch.')
        self.session = self.create_session(device == 'auto')
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (len(inputs) != 1 or inputs[0].name != 'image' or inputs[0].type != 'tensor(float)'
                or inputs[0].shape != [1, 3, 256, 256] or len(outputs) != 1
                or outputs[0].name != 'probabilities' or outputs[0].shape != [1, 1, 256, 256]
                or outputs[0].type != 'tensor(float)'):
            raise ValueError('Vessel ONNX tensor contract mismatch.')

    def create_session(self, gpu):
        return EyeCandidate.create_session(self, gpu)

    def predict_tensor(self, image):
        if (image.shape != (1, 3, 256, 256) or image.dtype != np.float32 or not np.isfinite(image).all()
                or image.min() < -1 or image.max() > 1):
            raise ValueError('Expected finite float32 RGB NCHW [-1,1], 256x256.')
        try:
            output = self.session.run(['probabilities'], {'image': image})[0]
        except Exception as error:
            if 'DmlExecutionProvider' not in self.session.get_providers():
                raise
            self.fallback = f'Vessel GPU execution failed: {type(error).__name__}; using CPU.'
            self.session = self.create_session(False)
            output = self.session.run(['probabilities'], {'image': image})[0]
        if (output.shape != (1, 1, 256, 256) or output.dtype != np.float32 or not np.isfinite(output).all()
                or output.min() < -1e-6 or output.max() > 1 + 1e-6):
            raise ValueError('Invalid vessel probabilities.')
        return output

    def close(self):
        self.session = None
