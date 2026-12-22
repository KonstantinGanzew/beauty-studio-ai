"""Strictly local, separately installed Marigold Lighting research adapter."""
import gc
import json
import os
from pathlib import Path
import sys

import numpy as np

from beautystudio.imaging import sample_max
from beautystudio.model_store import ROOT, digest
from scripts.download_marigold_research import CATALOG, CATALOG_SHA


def optional_environment():
    directory = ROOT / '.runtime/marigold-audit'
    if not directory.is_dir():
        raise RuntimeError('Install requirements-marigold-research.txt into .runtime/marigold-audit.')
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'


def validate_assets(directory):
    directory = Path(directory).resolve()
    if digest(CATALOG) != CATALOG_SHA:
        raise ValueError('Pinned Marigold asset catalog changed.')
    catalog = json.loads(CATALOG.read_text(encoding='utf-8'))
    for row in catalog['assets']:
        path = (directory / row['path']).resolve()
        if (not path.is_relative_to(directory) or not path.is_file()
                or path.stat().st_size != row['bytes'] or digest(path) != row['sha256']):
            raise ValueError('Missing or changed Marigold asset: ' + row['path'])
    return directory


class MarigoldReference:
    def __init__(self, directory, device='auto'):
        if device not in ('auto', 'cpu', 'cuda'):
            raise ValueError('Select auto, cpu or cuda.')
        self.directory = validate_assets(directory)
        optional_environment()
        import torch

        self.pipeline = None
        self.fallback = None
        self.device = ('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
        try:
            self._load(self.device)
        except RuntimeError as error:
            if self.device != 'cuda':
                raise
            self.fallback = 'CUDA initialization failed: ' + type(error).__name__
        if self.fallback:
            self._to_cpu()

    def _load(self, device):
        import torch
        from diffusers import MarigoldIntrinsicsPipeline

        # Explicit library class and safetensors; no remote code or model pickle.
        self.pipeline = MarigoldIntrinsicsPipeline.from_pretrained(
            str(self.directory), local_files_only=True, use_safetensors=True,
            variant='fp16', torch_dtype=torch.float16 if device == 'cuda' else torch.float32)
        self.pipeline.to(device)
        self.pipeline.set_progress_bar_config(disable=True)
        if self.pipeline.target_properties['target_names'] != ['albedo', 'shading', 'residual']:
            raise ValueError('Unexpected intrinsic output contract.')
        self.device = device

    def _to_cpu(self):
        import torch

        self.pipeline = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        # Reload fp16 source weights as float32. Never keep CPU half-precision kernels.
        self._load('cpu')

    def _forward(self, image, resolution, steps, seed):
        import torch

        generator = torch.Generator(device='cpu').manual_seed(seed)
        with torch.inference_mode():
            return self.pipeline(image, num_inference_steps=steps, ensemble_size=1,
                                 processing_resolution=resolution, match_input_resolution=True,
                                 batch_size=1, generator=generator, output_type='np').prediction

    def predict(self, pixels, *, resolution=768, steps=4, seed=42):
        maximum = sample_max(pixels)
        if (not 64 <= resolution <= 768 or resolution % 8 or not 1 <= steps <= 50
                or pixels.shape[0] * pixels.shape[1] > 4_000_000
                or min(pixels.shape[:2]) < 64 or not 0 <= seed < 2 ** 32):
            raise ValueError('Research bounds: 64..768 analysis pixels, 1..50 steps, <=4 MP input.')
        image = pixels.astype(np.float32) / maximum
        try:
            prediction = self._forward(image, resolution, steps, seed)
        except RuntimeError as error:
            if self.device != 'cuda':
                raise
            self.fallback = 'CUDA execution failed: ' + type(error).__name__
            # Exit the exception scope before releasing accelerator allocations.
            prediction = None
        if prediction is None:
            self._to_cpu()
            prediction = self._forward(image, resolution, steps, seed)
        prediction = np.asarray(prediction, dtype=np.float32)
        if (prediction.shape != (3, *pixels.shape) or not np.isfinite(prediction).all()
                or prediction.min() < 0 or prediction.max() > 1):
            raise ValueError('Invalid Marigold linear component output.')
        return prediction

    def close(self):
        self.pipeline = None
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
