"""RGB8/16 native adapter for the separately acquired reference network."""
import gc

import numpy as np

from beautystudio.imaging import sample_max
from .retouchformer_reference import RetouchFormerReference


class RetouchFormerNative:
    def __init__(self, directory, device='auto'):
        import torch

        if device not in ('auto', 'cpu', 'cuda'):
            raise ValueError('Select auto, cpu or cuda.')
        self.fallback = None
        selected = 'cuda' if device == 'auto' and torch.cuda.is_available() else 'cpu' if device == 'auto' else device
        failed = None
        try:
            self.reference = RetouchFormerReference(directory, selected)
        except RuntimeError as error:
            if selected != 'cuda':
                raise
            failed = type(error).__name__
        if failed:
            gc.collect()
            torch.cuda.empty_cache()
            self.reference = RetouchFormerReference(directory, 'cpu')
            self.fallback = 'CUDA initialization failed: '+failed+'; using CPU.'

    @property
    def device(self):
        return self.reference.device

    def _infer(self, image):
        import torch

        maximum = sample_max(image)
        tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).unsqueeze(0).to(self.device).float()/maximum*2-1
        with torch.inference_mode():
            result, _ = self.reference.model(tensor)
            array = result.cpu().numpy()
        return array

    def predict_tile(self, image):
        import torch

        sample_max(image)
        if image.shape != (512, 512, 3):
            raise ValueError('Expected a native RGB8/16 patch of 512x512 pixels.')
        try:
            array = self._infer(image)
        except RuntimeError as error:
            if self.device != 'cuda':
                raise
            self.fallback = 'CUDA execution failed: '+type(error).__name__+'; using CPU.'
            self.reference.model.to('cpu')
            self.reference.device = 'cpu'
            torch.cuda.empty_cache()
            array = self._infer(image)
        if array.shape != (1, 3, 512, 512) or not np.isfinite(array).all():
            raise ValueError('Invalid native reference output.')
        return (array[0].transpose(1, 2, 0)+1)*.5

    def close(self):
        self.reference.model = None
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
