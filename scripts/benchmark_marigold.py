"""Offline decomposition study; no application to original Photoshop documents."""
import argparse
import html
from importlib.metadata import version
import json
from pathlib import Path
import socket
import time

import numpy as np
from PIL import Image

from beautystudio.imaging import load_mask, load_rgb, sample_max
from beautystudio.model_store import ROOT, digest
from training.intrinsic_controls import linear_to_srgb, reconstruction_metrics, response_metrics
from training.marigold_reference import MarigoldReference


def preview(path, linear):
    pixels = np.round(np.clip(linear_to_srgb(linear), 0, 1) * 255).astype(np.uint8)
    Image.fromarray(pixels).save(path)


def benchmark(plan_path, output, device):
    if output.exists():
        raise ValueError('Use a new report directory.')
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    if plan['protocol'] != 'marigold-intrinsic-controls-v1':
        raise ValueError('Unexpected frozen protocol.')
    output.mkdir(parents=True)
    report = {'plan': plan, 'plan_sha256': digest(plan_path), 'device_requested': device,
              'rows': [], 'network_attempts': [], 'production_enabled': False,
              'code_sha256': {name: digest(ROOT / name) for name in (
                  'scripts/benchmark_marigold.py', 'training/marigold_reference.py',
                  'training/intrinsic_controls.py')}}
    connect = socket.socket.connect
    model = None

    def deny_network(instance, address):
        report['network_attempts'].append(str(address[0]))
        raise RuntimeError('Network disabled for local photo analysis.')

    socket.socket.connect = deny_network
    try:
        started = time.perf_counter()
        model = MarigoldReference(ROOT / '.artifacts/marigold-audit-v1/model', device)
        report['load_seconds'] = time.perf_counter() - started
        import torch
        torch.set_num_threads(6)
        report['versions'] = {name: version(name) for name in (
            'torch', 'diffusers', 'transformers', 'accelerate', 'safetensors', 'numpy')}
        if model.device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        for sample in plan['samples']:
            directory = ROOT / sample['directory']
            if digest(directory / 'mask.png') != sample['mask_sha256']:
                raise ValueError('Control mask changed.')
            mask = load_mask(directory / 'mask.png', (768, 768)) > 0
            baseline = None
            for variant in sample['variants']:
                for key in ('image', 'field'):
                    if digest(directory / variant[key]) != variant[key + '_sha256']:
                        raise ValueError('Frozen control changed.')
                pixels, _ = load_rgb(directory / variant['image'])
                image = pixels.astype(np.float32) / sample_max(pixels)
                field = np.load(directory / variant['field'], allow_pickle=False)
                started = time.perf_counter()
                components = model.predict(pixels, resolution=plan['resolution'],
                                           steps=plan['steps'], seed=plan['seed'])
                seconds = time.perf_counter() - started
                target = output / (sample['id'] + '-' + variant['id'])
                target.mkdir()
                np.save(target / 'components.npy', components, allow_pickle=False)
                Image.fromarray(np.round(image * 255).astype(np.uint8)).save(target / 'input.png')
                for index, name in enumerate(('albedo', 'shading', 'residual')):
                    preview(target / (name + '.png'), components[index])
                reconstruction, reconstructed = reconstruction_metrics(image, components)
                preview(target / 'reconstruction.png', reconstructed)
                row = {'id': target.name, 'variant': variant['id'], 'seconds': seconds,
                       'device': model.device, 'fallback': model.fallback,
                       'components_sha256': digest(target / 'components.npy'),
                       'component_min_max': [[float(c.min()), float(c.max())] for c in components],
                       'reconstruction': reconstruction}
                if variant['id'] == 'identity':
                    baseline = components
                    if sample == plan['samples'][0]:
                        repeat = model.predict(pixels, resolution=plan['resolution'],
                                               steps=plan['steps'], seed=plan['seed'])
                        np.save(target / 'repeat.npy', repeat, allow_pickle=False)
                        row['repeat'] = {'bit_exact': bool(np.array_equal(components, repeat)),
                                         'max_abs_error': float(np.abs(components - repeat).max()),
                                         'sha256': digest(target / 'repeat.npy')}
                else:
                    row['response'] = response_metrics(baseline, components, field, mask, variant['id'])
                report['rows'].append(row)
                (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
                print(json.dumps({'case': row['id'], 'seconds': seconds,
                                  'response': row.get('response')}), flush=True)
        report['cuda_peak_allocated_bytes'] = torch.cuda.max_memory_allocated() if model.device == 'cuda' else None
    finally:
        if model is not None:
            model.close()
        socket.socket.connect = connect
    report['completed'] = True
    report['all_diagnostic_gates_pass'] = all(r['response']['passes_diagnostic'] for r in report['rows'] if 'response' in r)
    (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    cells = []
    for row in report['rows']:
        cells.append('<h2>' + html.escape(row['id']) + '</h2><div class="row">')
        for name in ('input', 'albedo', 'shading', 'residual', 'reconstruction'):
            path = row['id'] + '/' + name + '.png'
            cells.append(f'<figure><a href="{path}"><img src="{path}"></a><figcaption>{name}</figcaption></figure>')
        cells.append('</div>')
    (output / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Intrinsic analysis</title>'
        '<style>body{background:#17191d;color:#eee;font:16px sans-serif;padding:24px}.row{display:flex;gap:8px}'
        'figure{margin:0;flex:1;min-width:0}img{width:100%}figcaption{text-align:center}</style>'
        '<h1>Marigold — decomposition research</h1><p>NASA engineering portraits. These are component estimates, '
        'not retouched photographs. Previews encode linear components to sRGB; reconstruction uses fitted scales. '
        'No expert retouch targets or physical intrinsic ground truth.</p>' + ''.join(cells), encoding='utf-8')
    print(json.dumps({'completed': True, 'report_sha256': digest(output / 'report.json'),
                      'all_diagnostic_gates_pass': report['all_diagnostic_gates_pass']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, default=ROOT / 'data/examples/intrinsic-controls-plan-v1.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    args = parser.parse_args()
    benchmark(args.plan.resolve(), args.output.resolve(), args.device)
