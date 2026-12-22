"""Research-only six-class eye anatomy from published Nahass et al. weights.

No disease measurements, vessel detector, RGB correction, or production registration.
"""
from dataclasses import dataclass
import json

import cv2
import numpy as np
from PIL import Image

from beautystudio.imaging import as_rgb8
from beautystudio.model_store import digest
from .eye_candidate import EyeCandidate
from .eye_regions import EYE_LOOPS, eye_regions

MODEL_REPOSITORY = 'grnahass/periorbital_segmentation'
MODEL_REVISION = 'e4bc5232e3eebbb2742881a65d788ec28e3ea002'
SOURCE_REVISION = '478cf63610a37d8d663c27ac46214892ef3dbbd9'
CHECKPOINT_SHA256 = '126a7070cc327e55f6bae5e10448eebdfb0180964babe5897c9566255741b21b'
CHECKPOINT_BYTES = 199010750
CLASSES = ['background', 'brow', 'sclera', 'iris', 'caruncle', 'lid']
ARCHITECTURE = 'nahass-resnet101-six-class-v1'


def prepare_eye_tensor(source):
    """Publisher inference convention: PIL bicubic RGB, ToTensor, (x-.5)/.5."""
    image = Image.fromarray(as_rgb8(source)).resize((256, 256), Image.Resampling.BICUBIC)
    data = np.asarray(image).transpose(2, 0, 1).astype(np.float32) / np.float32(255)
    return np.ascontiguousarray(((data - np.float32(.5)) / np.float32(.5))[None])


class PeriorbitalCandidate:
    """Reuse only ORT provider creation/close; the tensor contract is distinct."""
    def __init__(self, directory, device='auto'):
        if device not in ('auto', 'cpu'):
            raise ValueError('Device must be auto or cpu.')
        self.card = json.loads((directory / 'model-card.json').read_text(encoding='utf-8'))
        card = self.card
        if (card.get('format_version') != 1 or card.get('architecture') != ARCHITECTURE
                or card.get('source_checkpoint_sha256') != CHECKPOINT_SHA256 or card.get('classes') != CLASSES
                or card.get('input_shape') != [1, 3, 256, 256] or card.get('output_shape') != [1, 6, 256, 256]
                or card.get('input_range') != [-1, 1] or card.get('production_enabled') is not False
                or card.get('filename') != 'periorbital.onnx'):
            raise ValueError('Unsupported periorbital model card.')
        self.kind = 'periorbital'
        self.path = directory / card['filename']
        if self.path.stat().st_size != card['bytes'] or digest(self.path) != card['sha256']:
            raise ValueError('Periorbital model checksum mismatch.')
        self.fallback = None
        self.session = self.create_session(device == 'auto')
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (len(inputs) != 1 or inputs[0].name != 'image' or inputs[0].type != 'tensor(float)'
                or inputs[0].shape != [1, 3, 256, 256] or len(outputs) != 1
                or outputs[0].name != 'probabilities' or outputs[0].shape != [1, 6, 256, 256]
                or outputs[0].type != 'tensor(float)'):
            raise ValueError('Periorbital ONNX contract mismatch.')

    def predict_tensor(self, image):
        if (image.shape != (1, 3, 256, 256) or image.dtype != np.float32
                or not np.isfinite(image).all() or image.min() < -1 or image.max() > 1):
            raise ValueError('Expected finite float32 RGB NCHW [-1,1], 256x256.')
        try:
            output = self.session.run(['probabilities'], {'image': image})[0]
        except Exception as error:
            if 'DmlExecutionProvider' not in self.session.get_providers():
                raise
            self.fallback = f'Periorbital GPU execution failed: {type(error).__name__}; using CPU.'
            self.session = self.create_session(False)
            output = self.session.run(['probabilities'], {'image': image})[0]
        if (output.shape != (1, 6, 256, 256) or not np.isfinite(output).all()
                or output.min() < -1e-6 or output.max() > 1 + 1e-6
                or np.abs(output.sum(1) - 1).max() > 1e-4):
            raise ValueError('Invalid periorbital probabilities.')
        return output

    def probabilities(self, source):
        return self.predict_tensor(prepare_eye_tensor(source))[0].transpose(1, 2, 0)

    def create_session(self, gpu):
        return EyeCandidate.create_session(self, gpu)

    def close(self):
        self.session = None


def periorbital_regions(shape, landmarks):
    """Publisher ROI landmarks and odd-width split, clipped to real image pixels.

    No alignment/rotation: only analysis crops change size. Original RGB is untouched.
    A missing/closed/tiny eye is not enough evidence for automatic correction.
    """
    if len(shape) != 2 or min(shape) < 1:
        raise ValueError('Invalid image dimensions.')
    height, width = shape
    result = []
    for face_index, face in enumerate(landmarks):
        if face.shape != (478, 2) or not np.isfinite(face).all():
            continue
        points = face * [width, height]
        if (np.abs(points) > max(shape) * 4).any():
            continue
        eligible = {entry['sides'][0] for entry in eye_regions(shape, [face], 'single')}
        x0, x1 = max(0, int(points[139, 0])), min(width, int(points[383, 0]))
        y0, y1 = max(0, int(points[104, 1])), min(height, int(points[345, 1]))
        if x1 - x0 < 64 or y1 - y0 < 24:
            continue
        middle = (x1 - x0) // 2
        intervals = [('right', x0, x0 + middle), ('left', x0 + middle + (x1 - x0) % 2, x1)]
        for side, left, right in intervals:
            if side not in eligible:
                continue
            polygon = points[list(EYE_LOOPS[side])]
            # Reject a crop cutting through the eye instead of filling unseen content.
            if (polygon[:, 0].min() < left or polygon[:, 0].max() >= right
                    or polygon[:, 1].min() < y0 or polygon[:, 1].max() >= y1):
                continue
            result.append({'face_index': face_index, 'side': side, 'bounds': (left, y0, right, y1)})
    return result


@dataclass
class PeriorbitalSupport:
    candidate: np.ndarray
    protected: np.ndarray
    parts: list[dict]


def predict_periorbital_support(source, landmarks, model, semantic_eye=None, checkpoint=lambda: None):
    """Conservative candidate support, still requiring separate sclera/vessel labels."""
    # Validate RGB type/range even when no face is found.
    as_rgb8(source[:1, :1])
    height, width = source.shape[:2]
    if semantic_eye is not None and (semantic_eye.shape != (height, width)
            or not np.isfinite(semantic_eye).all() or semantic_eye.min() < 0 or semantic_eye.max() > 1):
        raise ValueError('Semantic eye probability must match the source and lie in [0,1].')
    geometry = np.zeros((height, width), np.uint8)
    protected = np.zeros_like(geometry)
    for region in eye_regions((height, width), landmarks, 'single'):
        x0, y0, x1, y1 = region['bounds']
        area = np.s_[y0:y1, x0:x1]
        np.maximum(geometry[area], region['geometry_support'], out=geometry[area])
        np.maximum(protected[area], region['protected_iris'], out=protected[area])
    candidate = np.zeros_like(geometry)
    parts = []
    for region in periorbital_regions((height, width), landmarks):
        checkpoint()
        x0, y0, x1, y1 = region['bounds']
        area = np.s_[y0:y1, x0:x1]
        patch = source[area]
        probabilities = model.probabilities(patch)
        if (probabilities.shape != (256, 256, 6) or not np.isfinite(probabilities).all()
                or probabilities.min() < 0 or probabilities.max() > 1
                or np.abs(probabilities.sum(-1) - 1).max() > 1e-4):
            raise ValueError('Invalid periorbital crop probabilities.')
        probabilities = cv2.resize(probabilities, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        checkpoint()
        catchlights = cv2.dilate((as_rgb8(patch).max(-1) >= 245).astype(np.uint8), np.ones((3, 3), np.uint8))
        # Protect iris, caruncle and eyelid uncertainty together, not just argmax.
        exclusions = (probabilities[..., 3:].sum(-1) >= .05) | (catchlights > 0)
        np.maximum(protected[area], exclusions.astype(np.uint8) * 255, out=protected[area])
        support = (probabilities[..., 2] >= .95) & (geometry[area] > 0)
        np.maximum(candidate[area], support.astype(np.uint8) * 255, out=candidate[area])
        parts.append({**region, 'probabilities': probabilities})
    if semantic_eye is not None:
        protected[semantic_eye < .95] = 255
    candidate[protected > 0] = 0
    return PeriorbitalSupport(candidate, protected, parts)
