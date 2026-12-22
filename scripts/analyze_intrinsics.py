"""Analyze a local sRGB PNG using optional Marigold weights; never alter its pixels."""
import argparse
import json
from pathlib import Path
import socket
import time

import cv2
import numpy as np
from PIL import Image

from beautystudio.imaging import as_rgb8, load_rgb, sample_max
from beautystudio.model_store import ROOT, digest
from scripts.benchmark_marigold import preview
from training.intrinsic_controls import reconstruction_metrics
from training.marigold_stable import MarigoldStable


def analyze(source_path, output, device, resolution, steps, seed, precision='auto'):
    if output.exists():
        raise ValueError('Choose a new output directory.')
    if not 64 <= resolution <= 768 or resolution % 8:
        raise ValueError('Analysis resolution must be a multiple of 8 between 64 and 768.')
    source_sha = digest(source_path)
    image, _ = load_rgb(source_path)
    original_shape = image.shape
    scale = min(1., resolution / max(image.shape[:2]))
    if scale < 1:
        image = cv2.resize(image, (max(1, round(image.shape[1] * scale)),
                                  max(1, round(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    if min(image.shape[:2]) < 64:
        raise ValueError('Image aspect ratio leaves fewer than 64 pixels on the shorter analysis side.')
    output.mkdir(parents=True)
    connect = socket.socket.connect
    attempts = []
    model = None

    def deny_network(instance, address):
        attempts.append(str(address[0]))
        raise RuntimeError('Network disabled for local photo analysis.')

    socket.socket.connect = deny_network
    try:
        started = time.perf_counter()
        model = MarigoldStable(ROOT / '.artifacts/marigold-audit-v1/model', device, precision)
        loaded = time.perf_counter()
        components = model.predict(image, resolution=resolution, steps=steps, seed=seed)
        finished = time.perf_counter()
        np.save(output / 'components.npy', components, allow_pickle=False)
        Image.fromarray(as_rgb8(image)).save(output / 'input-preview.png')
        for index, name in enumerate(('albedo', 'shading', 'residual')):
            preview(output / (name + '-preview.png'), components[index])
        metrics, reconstruction = reconstruction_metrics(image.astype(np.float32) / sample_max(image), components)
        preview(output / 'reconstruction-preview.png', reconstruction)
        report = {'source_filename': source_path.name, 'source_sha256': source_sha,
                  'original_shape_hwc': original_shape, 'analysis_shape_hwc': image.shape,
                  'source_dtype': str(image.dtype), 'component_order': ['albedo', 'shading', 'residual'],
                  'component_space': 'linear RGB float32; source and previews are sRGB',
                  'components_sha256': digest(output / 'components.npy'),
                  'device': model.device, 'fallback': model.fallback, 'seed': seed,
                  'precision_requested': precision, 'compute_dtype': str(model.pipeline.unet.dtype),
                  'initial_noise': model.last_noise.copy(),
                  'code_sha256': {path: digest(ROOT / path) for path in (
                      'scripts/analyze_intrinsics.py', 'training/marigold_reference.py', 'training/marigold_stable.py')},
                  'resolution': resolution, 'steps': steps,
                  'load_seconds': loaded - started, 'inference_seconds': finished - loaded,
                  'network_attempts': attempts, 'reconstruction': metrics,
                  'source_unchanged': digest(source_path) == source_sha,
                  'is_retouch_result': False, 'production_enabled': False}
        (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps({'report': str(output / 'report.json'), 'device': model.device,
                          'source_unchanged': report['source_unchanged']}))
    finally:
        if model is not None:
            model.close()
        socket.socket.connect = connect


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Local intrinsic analysis, not automatic retouch.')
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--resolution', type=int, default=768)
    parser.add_argument('--steps', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--precision', choices=('auto', 'float32'), default='auto')
    args = parser.parse_args()
    analyze(args.input.resolve(), args.output.resolve(), args.device, args.resolution, args.steps, args.seed, args.precision)
