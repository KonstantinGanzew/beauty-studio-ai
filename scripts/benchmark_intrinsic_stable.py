"""Evaluate every predeclared seed and their median on unchanged intrinsic controls."""
import html
from importlib.metadata import version
import json
import socket
import time

import numpy as np
from PIL import Image

from beautystudio.imaging import as_rgb8, load_mask, load_rgb, sample_max
from beautystudio.model_store import ROOT, digest
from scripts.benchmark_marigold import preview
from training.intrinsic_controls import reconstruction_metrics, response_metrics
from training.marigold_stable import MarigoldStable


def benchmark():
    plan_path = ROOT / 'data/examples/intrinsic-stable-plan-v1.json'
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    config = plan['controls']
    output = ROOT / '.artifacts/marigold-stable-controls-v1'
    output.mkdir(exist_ok=False)
    report = {'protocol': plan['protocol'], 'plan_sha256': digest(plan_path),
              'code_sha256': {path: digest(ROOT / path) for path in (
                  'training/marigold_reference.py', 'training/marigold_stable.py',
                  'training/intrinsic_controls.py', 'scripts/benchmark_intrinsic_stable.py')},
              'rows': [], 'network_attempts': [], 'completed': False, 'production_enabled': False}
    connect = socket.socket.connect
    model = None

    def deny_network(instance, address):
        report['network_attempts'].append(str(address[0]))
        raise RuntimeError('Network disabled for local intrinsic controls.')

    socket.socket.connect = deny_network
    try:
        model = MarigoldStable(ROOT / '.artifacts/marigold-audit-v1/model', 'auto', config['compute_precision'])
        import torch
        torch.set_num_threads(6)
        report['versions'] = {name: version(name) for name in ('torch', 'diffusers', 'transformers', 'numpy')}
        if model.device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        for sample in plan['samples']:
            directory = ROOT / sample['directory']
            if digest(directory / 'mask.png') != sample['mask_sha256']:
                raise ValueError('Frozen mask changed.')
            mask = load_mask(directory / 'mask.png', (768, 768)) > 0
            baselines = {}
            for variant in sample['variants']:
                for key in ('image', 'field'):
                    if digest(directory / variant[key]) != variant[key + '_sha256']:
                        raise ValueError('Frozen input or intervention changed.')
                pixels, _ = load_rgb(directory / variant['image'])
                field = np.load(directory / variant['field'], allow_pickle=False)
                target = output / (sample['id'] + '-' + variant['id'])
                target.mkdir()
                row = {'id': target.name, 'variant': variant['id'], 'seeds': []}
                arrays = []
                for seed in config['seeds']:
                    started = time.perf_counter()
                    components = model.predict(pixels, resolution=config['resolution'], steps=config['steps'], seed=seed)
                    seconds = time.perf_counter() - started
                    np.save(target / f'seed-{seed}.npy', components, allow_pickle=False)
                    arrays.append(components)
                    item = {'seed': seed, 'seconds': seconds, 'device': model.device, 'fallback': model.fallback,
                            'noise': model.last_noise.copy(), 'components_sha256': digest(target / f'seed-{seed}.npy')}
                    if variant['id'] == 'identity':
                        baselines[seed] = components
                    else:
                        item['response'] = response_metrics(baselines[seed], components, field, mask, variant['id'])
                    row['seeds'].append(item)
                    print(json.dumps({'case': row['id'], 'seed': seed, 'seconds': seconds,
                                      'response': item.get('response')}), flush=True)
                stacked = np.stack(arrays)
                median = np.median(stacked, axis=0).astype(np.float32)
                np.save(target / 'median.npy', median, allow_pickle=False)
                row['median_sha256'] = digest(target / 'median.npy')
                row['seed_mean_abs_deviation_from_median_per_component'] = [
                    float(np.abs(stacked[:, index] - median[index]).mean()) for index in range(3)]
                if variant['id'] == 'identity':
                    baselines['median'] = median
                else:
                    row['median_response'] = response_metrics(baselines['median'], median, field, mask, variant['id'])
                Image.fromarray(as_rgb8(pixels)).save(target / 'input.png')
                for index, name in enumerate(('albedo', 'shading', 'residual')):
                    preview(target / (name + '.png'), median[index])
                row['reconstruction'], reconstructed = reconstruction_metrics(pixels.astype(np.float32) / sample_max(pixels), median)
                preview(target / 'reconstruction.png', reconstructed)
                report['rows'].append(row)
                (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        report['cuda_peak_allocated_bytes'] = torch.cuda.max_memory_allocated() if model.device == 'cuda' else None
    finally:
        if model is not None:
            model.close()
        socket.socket.connect = connect
    report['passed_by_seed'] = {str(seed): sum(item['response']['passes_diagnostic']
        for row in report['rows'] for item in row['seeds'] if item['seed'] == seed and 'response' in item)
        for seed in config['seeds']}
    report['passed_by_median'] = sum(row['median_response']['passes_diagnostic'] for row in report['rows'] if 'median_response' in row)
    report['completed'] = True
    (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    cells = []
    for row in report['rows']:
        cells.append('<h2>' + html.escape(row['id']) + '</h2><div class="row">')
        for name in ('input', 'albedo', 'shading', 'residual', 'reconstruction'):
            path = row['id'] + '/' + name + '.png'
            cells.append(f'<figure><a href="{path}"><img src="{path}"></a><figcaption>{name}</figcaption></figure>')
        cells.append('</div>')
    (output / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Intrinsic seed study</title>'
        '<style>body{background:#17191d;color:#eee;font:16px sans-serif;padding:24px}.row{display:flex;gap:8px}'
        'figure{margin:0;flex:1;min-width:0}img{width:100%}figcaption{text-align:center}</style>'
        '<h1>Marigold — fixed latent values, median of seeds 42/43/44</h1>'
        '<p>NASA engineering portraits. These component estimates are not retouched images. '
        'All three seeds are reported; none was selected after seeing results. '
        'Previews encode linear outputs to sRGB; reconstruction uses fitted scales.</p>' + ''.join(cells), encoding='utf-8')
    print(json.dumps({'report_sha256': digest(output / 'report.json'), 'passed_by_seed': report['passed_by_seed'],
                      'passed_by_median': report['passed_by_median']}))


if __name__ == '__main__':
    benchmark()
