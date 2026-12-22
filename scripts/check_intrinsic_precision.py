"""Measure actual CPU/CUDA arithmetic with exactly the same initial latent values."""
import argparse
import json
from pathlib import Path
import socket
import time

import numpy as np

from beautystudio.imaging import load_rgb
from beautystudio.model_store import ROOT, digest
from training.marigold_reference import optional_environment
from training.marigold_stable import MarigoldStable, canonical_noise, latent_shape


def check(output=None):
    plan_path = ROOT / 'data/examples/intrinsic-stable-plan-v1.json'
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    config = plan['numerical']
    source_path = ROOT / config['input']
    if digest(source_path) != config['sha256']:
        raise ValueError('Frozen numeric diagnostic input changed.')
    pixels, _ = load_rgb(source_path)
    output = (output or ROOT / '.artifacts/marigold-precision-v2').resolve()
    output.mkdir(exist_ok=False)
    optional_environment()
    import torch
    torch.set_num_threads(6)
    if not torch.cuda.is_available():
        raise RuntimeError('This precision experiment requires an available CUDA device.')
    initial = canonical_noise(latent_shape(*pixels.shape[:2], config['resolution']), config['seed'])
    np.save(output / 'initial-latents.npy', initial.numpy(), allow_pickle=False)
    report = {'protocol': plan['protocol'], 'plan_sha256': digest(plan_path),
              'input_sha256': digest(source_path), 'initial_latents_sha256': digest(output / 'initial-latents.npy'),
              'code_sha256': {path: digest(ROOT / path) for path in (
                  'training/marigold_reference.py', 'training/marigold_stable.py', 'scripts/check_intrinsic_precision.py')},
              'rows': [], 'network_attempts': [], 'injected_forward_devices': [], 'completed': False}
    connect = socket.socket.connect
    model = None

    def deny_network(instance, address):
        report['network_attempts'].append(str(address[0]))
        raise RuntimeError('Network disabled for local precision experiment.')

    def evaluate(kind):
        before = torch.get_rng_state().clone()
        cuda_before = torch.cuda.get_rng_state().clone()
        flags = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        started = time.perf_counter()
        result = model.predict(pixels, resolution=config['resolution'], steps=config['steps'], seed=config['seed'])
        elapsed = time.perf_counter() - started
        np.save(output / (kind + '.npy'), result, allow_pickle=False)
        row = {'kind': kind, 'device': model.device, 'precision_requested': model.precision,
               'seconds': elapsed, 'fallback': model.fallback, 'noise': model.last_noise.copy(),
               'dtype': str(model.pipeline.unet.dtype), 'sha256': digest(output / (kind + '.npy')),
               'global_cpu_rng_unchanged': bool(torch.equal(before, torch.get_rng_state())),
               'global_cuda_rng_unchanged': bool(torch.equal(cuda_before, torch.cuda.get_rng_state())),
               'backend_flags_restored': flags == (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)}
        report['rows'].append(row)
        (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(row), flush=True)

    socket.socket.connect = deny_network
    try:
        model = MarigoldStable(ROOT / '.artifacts/marigold-audit-v1/model', 'cuda', 'auto')
        evaluate('cuda-half')
        evaluate('cuda-half-repeat')
        forward = model._forward

        def inject_once(image, resolution, steps, seed):
            report['injected_forward_devices'].append(model.device)
            if model.device == 'cuda':
                raise RuntimeError('Controlled CUDA failure; no actual OOM induced.')
            return forward(image, resolution, steps, seed)

        model._forward = inject_once
        evaluate('forced-cpu')
        evaluate('cpu-repeat')
        model.close()
        model = MarigoldStable(ROOT / '.artifacts/marigold-audit-v1/model', 'cuda', 'float32')
        evaluate('cuda-float32')
        model.close()
        model = MarigoldStable(ROOT / '.artifacts/marigold-audit-v1/model', 'cpu', 'auto')
        evaluate('fresh-cpu')
    finally:
        if model is not None:
            model.close()
        socket.socket.connect = connect
    arrays = {r['kind']: np.load(output / (r['kind'] + '.npy'), allow_pickle=False) for r in report['rows']}
    report['comparisons'] = {}
    for kind in ('cuda-half', 'cpu-repeat', 'cuda-float32', 'fresh-cpu'):
        delta = np.abs(arrays[kind] - arrays['forced-cpu'])
        report['comparisons'][kind + '_vs_forced_cpu'] = {
            'bit_exact': bool(not np.any(delta)), 'max_abs_error': float(delta.max()),
            'mean_abs_error': float(delta.mean()),
            'per_component_max_abs_error': [float(component.max()) for component in delta]}
    report['cuda_repeat_bit_exact'] = bool(np.array_equal(arrays['cuda-half'], arrays['cuda-half-repeat']))
    report['initial_latents_identical'] = len({r['noise']['float32_sha256'] for r in report['rows']}) == 1
    report['completed'] = True
    (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'report_sha256': digest(output / 'report.json'), 'comparisons': report['comparisons']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    check(args.output)
