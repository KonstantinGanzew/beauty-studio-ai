"""Exercise the real CPU model after one controlled CUDA execution failure."""
import json
import socket
import time

import cv2
import numpy as np

from beautystudio.imaging import load_rgb, save_rgb
from beautystudio.model_store import ROOT, digest
from training.marigold_reference import MarigoldReference, optional_environment


def check():
    output = ROOT / '.artifacts/marigold-cpu-v1'
    output.mkdir(exist_ok=False)
    plan_path = ROOT / 'data/examples/intrinsic-controls-plan-v1.json'
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    sample = plan['samples'][0]
    variant = sample['variants'][0]
    source_path = ROOT / sample['directory'] / variant['image']
    if variant['id'] != 'identity' or digest(source_path) != variant['image_sha256']:
        raise ValueError('Pinned diagnostic source changed.')
    source, profile = load_rgb(source_path)
    source = np.round(cv2.resize(source.astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA)).astype(np.uint16)
    save_rgb(output / 'input.png', source, profile)
    optional_environment()
    import torch
    torch.set_num_threads(6)
    if not torch.cuda.is_available():
        raise RuntimeError('This controlled fallback experiment requires CUDA.')
    connect = socket.socket.connect
    attempts, calls, rows = [], [], []

    def deny_network(instance, address):
        attempts.append(str(address[0]))
        raise RuntimeError('Network disabled for CPU fallback diagnostic.')

    socket.socket.connect = deny_network
    model = None
    try:
        model = MarigoldReference(ROOT / '.artifacts/marigold-audit-v1/model', 'cuda')
        forward = model._forward

        def inject_once(image, resolution, steps, seed):
            calls.append(model.device)
            if model.device == 'cuda':
                raise RuntimeError('Controlled CUDA failure; no actual OOM induced.')
            return forward(image, resolution, steps, seed)

        for kind in ('cuda', 'forced-fallback', 'cpu-repeat'):
            if kind == 'forced-fallback':
                model._forward = inject_once
            rng_before = torch.get_rng_state().clone()
            started = time.perf_counter()
            components = model.predict(source, resolution=256, steps=4, seed=42)
            elapsed = time.perf_counter() - started
            np.save(output / (kind + '.npy'), components, allow_pickle=False)
            rows.append({'kind': kind, 'device': model.device, 'seconds': elapsed,
                         'fallback': model.fallback, 'global_cpu_rng_unchanged': bool(torch.equal(rng_before, torch.get_rng_state())),
                         'sha256': digest(output / (kind + '.npy'))})
            print(json.dumps(rows[-1]), flush=True)
        model.close()
        model = MarigoldReference(ROOT / '.artifacts/marigold-audit-v1/model', 'cpu')
        started = time.perf_counter()
        direct = model.predict(source, resolution=256, steps=4, seed=42)
        np.save(output / 'cpu-fresh.npy', direct, allow_pickle=False)
        rows.append({'kind': 'cpu-fresh', 'device': model.device, 'seconds': time.perf_counter() - started,
                     'fallback': model.fallback, 'sha256': digest(output / 'cpu-fresh.npy')})
    finally:
        if model is not None:
            model.close()
        socket.socket.connect = connect
    arrays = {r['kind']: np.load(output / (r['kind'] + '.npy'), allow_pickle=False) for r in rows}
    comparisons = {}
    for kind in ('cuda', 'cpu-repeat', 'cpu-fresh'):
        delta = np.abs(arrays[kind] - arrays['forced-fallback'])
        comparisons[kind + '_vs_fallback'] = {'bit_exact': bool(not np.any(delta)),
                                              'max_abs_error': float(delta.max()), 'mean_abs_error': float(delta.mean())}
    report = {'protocol': 'marigold-cpu-fallback-v1', 'input_sha256': digest(output / 'input.png'),
              'plan_sha256': digest(plan_path), 'code_sha256': digest(ROOT / 'training/marigold_reference.py'),
              'resolution': 256, 'steps': 4, 'seed': 42, 'rows': rows, 'comparisons': comparisons,
              'injected_forward_devices': calls, 'network_attempts': attempts,
              'scope': 'Numerical CPU/fallback diagnostic at 256 pixels; not a portrait quality evaluation.'}
    (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'report_sha256': digest(output / 'report.json'), 'comparisons': comparisons}), flush=True)


if __name__ == '__main__':
    check()
