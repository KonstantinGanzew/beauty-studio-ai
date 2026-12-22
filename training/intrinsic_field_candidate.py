"""Local selected-checkpoint decoder with CPU recovery; never registers a production module."""
import gc
import json
from pathlib import Path

import numpy as np
import torch

from beautystudio.model_store import ROOT, digest
from .intrinsic_features import CHANNELS, GRID, LIMIT, rgb_control
from .intrinsic_field_net import IntrinsicFieldNet


class IntrinsicFieldCandidate:
    def __init__(self, directory, variant='rgb-intrinsic', device='auto'):
        if variant not in ('rgb-control', 'rgb-intrinsic') or device not in ('auto', 'cpu', 'cuda'):
            raise ValueError('Unknown trained decoder variant or device.')
        directory = Path(directory).resolve()
        report = json.loads((directory/'report.json').read_text(encoding='utf-8'))
        items = [item for item in report['variants'] if item['variant'] == variant]
        if not report['completed'] or len(items) != 1:
            raise ValueError('A completed, uniquely selected decoder is required.')
        for path in ('training/intrinsic_features.py', 'training/intrinsic_field_net.py'):
            if digest(ROOT/path) != report['code_sha256'].get(path):
                raise ValueError('Decoder feature or architecture contract changed.')
        item = items[0]
        checkpoint = (directory/variant/'best.pt').resolve()
        if not checkpoint.is_relative_to(directory) or digest(checkpoint) != item['checkpoint_sha256']:
            raise ValueError('Selected decoder checkpoint changed.')
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if (payload.get('architecture') != 'intrinsic-field-decoder-v1' or payload.get('variant') != variant
                or payload.get('plan_sha256') != report['plan_sha256'] or payload.get('step') != item['best_step']):
            raise ValueError('Selected checkpoint metadata does not match the completed study.')
        self.variant, self.plan_sha256 = variant, report['plan_sha256']
        self.training_report_sha256 = digest(directory/'report.json')
        self.checkpoint_sha256, self.selection_step = item['checkpoint_sha256'], item['best_step']
        self.validation_passed = item['metrics']['passed'] is True
        self.state, self.model, self.fallback = payload['state'], None, None
        self.device = 'cuda' if device != 'cpu' and torch.cuda.is_available() else 'cpu'
        if device == 'cuda' and self.device == 'cpu':
            self.fallback = 'CUDA unavailable; selected CPU.'
        try:
            self._load(self.device)
        except RuntimeError as error:
            if self.device != 'cuda':
                raise
            self.fallback = 'CUDA initialization failed: '+type(error).__name__
        if self.model is None and self.device == 'cuda':
            self._to_cpu()

    def _load(self, device):
        model = IntrinsicFieldNet().eval()
        model.load_state_dict(self.state, strict=True)
        model.to(device)
        self.model, self.device = model, device

    def _to_cpu(self):
        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except RuntimeError:
                pass  # Device cleanup must not prevent a fresh CPU load.
        self._load('cpu')

    def _forward(self, inputs):
        prepared = rgb_control(inputs) if self.variant == 'rgb-control' else inputs.copy()
        tensor = torch.from_numpy(prepared[None]).to(self.device)
        old_matmul, old_cudnn = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            with torch.inference_mode():
                return self.model(tensor)[0].cpu().numpy().copy()
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old_matmul, old_cudnn

    def predict(self, inputs):
        if (inputs.dtype != np.float32 or inputs.shape != (CHANNELS, GRID, GRID)
                or not np.isfinite(inputs).all() or np.abs(inputs).max() > 1+1e-6):
            raise ValueError('Expected finite float32 features, shape 15x96x96 and values within -1..1.')
        if self.model is None:
            raise RuntimeError('Decoder is closed.')
        try:
            result = self._forward(inputs)
        except RuntimeError as error:
            if self.device != 'cuda':
                raise
            self.fallback = 'CUDA execution failed: '+type(error).__name__
            result = None
        if result is None:
            self._to_cpu()
            result = self._forward(inputs)
        if result.shape != (1, GRID, GRID) or not np.isfinite(result).all() or np.abs(result).max() > LIMIT+1e-6:
            raise ValueError('Invalid learned exposure field.')
        return result

    def close(self):
        self.model = self.state = None
        gc.collect()
