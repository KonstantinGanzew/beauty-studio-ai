"""Neural hair probability and portrait alpha research; no stray-hair removal."""
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from beautystudio.imaging import as_rgb8
from beautystudio.model_store import digest

MODNET_SHA256 = '07c308cf0fc7e6e8b2065a12ed7fc07e1de8febb7dc7839d7b7f15dd66584df9'
HAIR_SHA256 = '2628cf3ce5f695f604cbea2841e00befcaa3624bf80caf3664bef2656d59bf84'


def analysis_size(shape, short_edge=512, max_edge=1024):
    if len(shape) != 2 or min(shape) < 1 or short_edge % 32 or max_edge % 32 or not 32 <= short_edge <= max_edge <= 1024:
        raise ValueError('Invalid portrait analysis dimensions.')
    scale = min(short_edge / min(shape), max_edge / max(shape))
    height, width = (int(value * scale) // 32 * 32 for value in shape)
    if min(height, width) < 32:
        raise ValueError('Panoramic aspect ratios are outside this portrait research contract.')
    return height, width


def prepare_matte_tensor(rgb, short_edge=512, max_edge=1024):
    image = as_rgb8(rgb)
    height, width = analysis_size(image.shape[:2], short_edge, max_edge)
    resized = np.asarray(Image.fromarray(image).resize((width, height), Image.Resampling.BILINEAR))
    tensor = (resized.astype(np.float32) / np.float32(255) - np.float32(.5)) / np.float32(.5)
    return np.ascontiguousarray(tensor.transpose(2, 0, 1)[None])


class PortraitMatte:
    def __init__(self, path: Path, device='auto'):
        if device not in ('auto', 'cpu'):
            raise ValueError('Device must be auto or cpu.')
        if path.stat().st_size != 25888640 or digest(path) != MODNET_SHA256:
            raise ValueError('Only the pinned MODNet ONNX export is supported.')
        self.path, self.fallback = path, None
        self.session = self.create_session(device == 'auto')
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (len(inputs) != 1 or inputs[0].name != 'input' or inputs[0].type != 'tensor(float)'
                or inputs[0].shape != ['batch_size', 3, 'height', 'width'] or len(outputs) != 1
                or outputs[0].name != 'output' or outputs[0].shape != ['batch_size', 1, 'height', 'width']
                or outputs[0].type != 'tensor(float)'):
            raise ValueError('Unexpected MODNet tensor contract.')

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
            self.fallback = f'Matting GPU initialization failed: {type(error).__name__}; using CPU.'
            return self.create_session(False)

    def predict_tensor(self, tensor):
        if (tensor.ndim != 4 or tensor.shape[:2] != (1, 3) or tensor.dtype != np.float32
                or any(size % 32 or not 32 <= size <= 1024 for size in tensor.shape[2:])
                or not np.isfinite(tensor).all() or tensor.min() < -1 or tensor.max() > 1):
            raise ValueError('Expected finite float32 RGB NCHW [-1,1], bounded dimensions divisible by 32.')
        try:
            result = self.session.run(['output'], {'input': tensor})[0]
        except Exception as error:
            if 'DmlExecutionProvider' not in self.session.get_providers():
                raise
            self.fallback = f'Matting GPU execution failed: {type(error).__name__}; using CPU.'
            self.session = self.create_session(False)
            result = self.session.run(['output'], {'input': tensor})[0]
        if (result.shape != (1, 1, *tensor.shape[2:]) or result.dtype != np.float32 or not np.isfinite(result).all()
                or result.min() < -1e-5 or result.max() > 1 + 1e-5):
            raise ValueError('Invalid portrait alpha output.')
        return np.clip(result, 0, 1)

    def predict(self, rgb):
        return self.predict_tensor(prepare_matte_tensor(rgb))[0, 0]

    def close(self):
        self.session = None


class HairProbability:
    def __init__(self, path: Path):
        if path.stat().st_size != 781618 or digest(path) != HAIR_SHA256:
            raise ValueError('Only the pinned MediaPipe hair segmenter is supported.')
        import mediapipe as mp
        options = mp.tasks.vision.ImageSegmenterOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(path), delegate=mp.tasks.BaseOptions.Delegate.CPU),
            running_mode=mp.tasks.vision.RunningMode.IMAGE, output_category_mask=False, output_confidence_masks=True)
        self.runner = mp.tasks.vision.ImageSegmenter.create_from_options(options)
        if list(self.runner.labels) != ['background', 'hair']:
            self.runner.close()
            raise ValueError('Unexpected hair segmentation class order.')

    def predict(self, rgb):
        import mediapipe as mp
        image = Image.fromarray(as_rgb8(rgb))
        image.thumbnail((1024, 1024), Image.Resampling.BILINEAR)
        result = self.runner.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image)))
        if len(result.confidence_masks) != 2:
            raise ValueError('Expected background and hair probability maps.')
        probability = np.array(result.confidence_masks[1].numpy_view(), copy=True).reshape(image.height, image.width)
        if not np.isfinite(probability).all() or probability.min() < 0 or probability.max() > 1:
            raise ValueError('Invalid hair probabilities.')
        return probability

    def close(self):
        self.runner.close()
