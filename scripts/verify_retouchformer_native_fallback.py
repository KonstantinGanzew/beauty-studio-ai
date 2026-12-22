"""Force one CUDA execution failure and verify real CPU inference on native RGB16."""
import argparse
import json
from pathlib import Path
import socket
import sys
import time

import numpy as np

from beautystudio.imaging import load_rgb, save_rgb
from beautystudio.model_store import ROOT, digest
from training.retouchformer_reference import CATALOG


def verify(args):
    import torch
    from training.retouchformer_native import RetouchFormerNative

    if args.output.exists() or not torch.cuda.is_available():
        raise ValueError('This probe requires CUDA and a new output directory.')
    source, profile = load_rgb(args.input)
    if source.dtype != np.uint16:
        raise ValueError('Use an RGB16 fixture to verify native precision.')
    left, top = args.crop
    if not (0 <= left <= source.shape[1]-512 and 0 <= top <= source.shape[0]-512):
        raise ValueError('Crop must fit the input without resizing.')
    tile = source[top:top+512, left:left+512].copy()
    del source
    source_hash = digest(args.input)
    args.output.mkdir(parents=True)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    attempts, connection = [], socket.socket.connect

    def deny_network(instance, address):
        attempts.append(str(address[0]))
        raise RuntimeError('Network disabled for the inference probe.')

    class FailFirstCUDA(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.original = model
            self.cuda_failures, self.cpu_calls = 0, 0

        def forward(self, tensor):
            if tensor.device.type == 'cuda':
                self.cuda_failures += 1
                raise RuntimeError('Deliberate single CUDA failure for the fallback probe.')
            self.cpu_calls += 1
            return self.original(tensor)

    model = None
    socket.socket.connect = deny_network
    try:
        model = RetouchFormerNative(args.model_dir, 'cuda')
        wrapper = FailFirstCUDA(model.reference.model)
        model.reference.model = wrapper
        started = time.perf_counter()
        fallback = model.predict_tile(tile)
        fallback_seconds = time.perf_counter()-started
        print(json.dumps({'fallback_complete': True, 'seconds': fallback_seconds}), flush=True)
        if model.device != 'cpu' or not model.fallback or wrapper.cuda_failures != 1:
            raise ValueError('CPU fallback was not taken exactly once.')
        started = time.perf_counter()
        cpu = model.predict_tile(tile)
        cpu_seconds = time.perf_counter()-started
        fallback_reason = model.fallback
    finally:
        if model:
            model.close()
        socket.socket.connect = connection
    if digest(args.input) != source_hash:
        raise ValueError('Input changed during the probe.')
    output = np.rint(np.clip(fallback, 0, 1)*65535).astype(np.uint16)
    save_rgb(args.output / 'input-crop.png', tile, profile)
    save_rgb(args.output / 'cpu-result.png', output, profile)
    np.save(args.output / 'cpu-normalized.npy', cpu)
    np.save(args.output / 'fallback-normalized.npy', fallback)
    repeated = np.rint(np.clip(cpu, 0, 1)*65535).astype(np.uint16)
    report = {
        'protocol': 'retouchformer-native-fallback-v1', 'source_sha256': source_hash,
        'crop_xy': [left, top], 'shape': list(tile.shape), 'dtype': str(tile.dtype),
        'source_unchanged': True, 'forced_cuda_failures': wrapper.cuda_failures,
        'real_cpu_calls': wrapper.cpu_calls, 'final_device': 'cpu', 'fallback': fallback_reason,
        'normalized_max_difference': float(np.abs(fallback-cpu).max()),
        'normalized_mean_difference': float(np.abs(fallback-cpu).astype(np.float64).mean()),
        'rgb16_max_difference': int(np.abs(output.astype(np.int32)-repeated.astype(np.int32)).max()),
        'rgb16_changed_channels': int(np.count_nonzero(output != repeated)),
        'bitwise_repeat_passed': bool(wrapper.cpu_calls == 2 and np.array_equal(fallback, cpu)),
        'output_has_non_rgb8_steps': bool(np.any(output % 257)),
        'fallback_seconds': fallback_seconds, 'cpu_seconds': cpu_seconds,
        'network_attempts': attempts, 'catalog_sha256': digest(CATALOG),
        'files_sha256': {name: digest(args.output / name) for name in ('input-crop.png', 'cpu-result.png', 'cpu-normalized.npy', 'fallback-normalized.npy')},
        'source_hashes': {name: digest(ROOT / name) for name in ('scripts/verify_retouchformer_native_fallback.py',
                          'training/retouchformer_native.py', 'training/retouchformer_reference.py')},
        'limitation': 'Injected forward exception, not an actual GPU out-of-memory event; same loaded parameters used for two real CPU calls. RGB16 fixture has synthetic low bits.'}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(report), flush=True)
    if not report['bitwise_repeat_passed']:
        raise ValueError('CPU repeat differed; diagnostic arrays and report were saved.')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--crop', nargs=2, type=int, default=[2300, 800])
    parser.add_argument('--dependency-dir', type=Path, action='append', default=[])
    args = parser.parse_args()
    for path in args.dependency_dir:
        sys.path.insert(0, str(path.resolve()))
    verify(args)
