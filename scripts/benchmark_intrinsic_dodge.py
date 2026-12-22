"""Measure actual bounded retouch candidates without passing clean targets to inference."""
import html
import json
import socket
import time

import numpy as np
from PIL import Image

from beautystudio.faces import FaceEngine
from beautystudio.imaging import as_rgb8, load_mask, load_rgb, sample_max, save_rgb
from beautystudio.model_store import ROOT, digest
from training.intrinsic_dodge import predict


def mean_rgb8_error(first, second, mask):
    if not mask.any():
        return 0.
    return float(np.abs(first.astype(np.float32)-second)[mask].mean()*255/sample_max(first))


def benchmark():
    plan_path = ROOT / 'data/examples/intrinsic-dodge-plan-v1.json'
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    previous_path = ROOT / '.artifacts/marigold-stable-controls-v1/report.json'
    if digest(previous_path) != plan['components_report_sha256']:
        raise ValueError('Frozen neural component report changed.')
    previous = json.loads(previous_path.read_text(encoding='utf-8'))
    indexed = {row['id']: row for row in previous['rows']}
    output = ROOT / '.artifacts/intrinsic-dodge-v1'
    output.mkdir(exist_ok=False)
    report = {'protocol': plan['protocol'], 'plan_sha256': digest(plan_path),
              'code_sha256': {path: digest(ROOT / path) for path in (
                  'training/intrinsic_dodge.py', 'scripts/benchmark_intrinsic_dodge.py',
                  'beautystudio/volumes.py', 'beautystudio/faces.py', 'beautystudio/photometric.py')},
              'rows': [], 'network_attempts': [], 'completed': False, 'production_enabled': False,
              'new_marigold_inference_calls': 0, 'cached_marigold_seed_outputs_per_input': 3}
    connect = socket.socket.connect
    faces = None

    def deny_network(instance, address):
        report['network_attempts'].append(str(address[0]))
        raise RuntimeError('Network disabled for local Dodge & Burn study.')

    socket.socket.connect = deny_network
    try:
        faces = FaceEngine()
        for sample in plan['samples']:
            directory = ROOT / sample['directory']
            if digest(directory / 'mask.png') != sample['mask_sha256']:
                raise ValueError('Frozen skin mask changed.')
            mask = load_mask(directory / 'mask.png', (768, 768)) > 0
            original_row = next(v for v in sample['variants'] if v['id'] == 'identity')
            for variant in sample['variants']:
                for key in ('image', 'field'):
                    if digest(directory / variant[key]) != variant[key + '_sha256']:
                        raise ValueError('Frozen control changed.')
                source, profile = load_rgb(directory / variant['image'])
                key = sample['id'] + '-' + variant['id']
                component_path = previous_path.parent / key / 'median.npy'
                if digest(component_path) != indexed[key]['median_sha256']:
                    raise ValueError('Neural component array changed.')
                components = np.load(component_path, allow_pickle=False)
                for method in plan['methods']:
                    started = time.perf_counter()
                    result, fields, valid, protected, fit = predict(source, components, mask, faces, method)
                    seconds = time.perf_counter()-started
                    # Reference and intervention map are loaded only after prediction.
                    target, _ = load_rgb(directory / original_row['image']) if variant['id'] == 'neutral-shadow' else (source, profile)
                    intervention = np.load(directory / variant['field'], allow_pickle=False)
                    region = (np.max(np.abs(intervention), axis=-1) > .02) & mask
                    unchanged = mask & (np.max(np.abs(intervention), axis=-1) == 0)
                    before = mean_rgb8_error(source, target, region)
                    after = mean_rgb8_error(result, target, region)
                    delta = np.abs(result.astype(np.int32)-source.astype(np.int32))
                    case = output / (key + '-' + method)
                    case.mkdir()
                    for name, pixels in (('input', source), ('result', result), ('target', target)):
                        save_rgb(case / (name + '.png'), pixels, profile)
                        Image.fromarray(as_rgb8(pixels)).save(case / (name + '-preview.png'))
                    np.save(case / 'fields.npy', fields, allow_pickle=False)
                    Image.fromarray(valid.astype(np.uint8)*255).save(case / 'mask.png')
                    Image.fromarray(protected.astype(np.uint8)*255).save(case / 'protected.png')
                    ev = fields[..., 0]/.25
                    colour = np.full((*ev.shape, 3), 127., np.float32)
                    colour[..., 0] += 128*ev
                    colour[..., 2] -= 128*ev
                    Image.fromarray(np.round(np.clip(colour, 0, 255)).astype(np.uint8)).save(case / 'field-preview.png')
                    row = {'id': case.name, 'sample': sample['id'], 'variant': variant['id'], 'method': method,
                           'seconds_excluding_io': seconds, 'fit': fit,
                           'input_sha256': variant['image_sha256'], 'components_sha256': digest(component_path),
                           'result_sha256': digest(case / 'result.png'), 'fields_sha256': digest(case / 'fields.npy'),
                           'mask_sha256': digest(case / 'mask.png'), 'protected_sha256': digest(case / 'protected.png'),
                           'before_region_mae_rgb8': before, 'after_region_mae_rgb8': after,
                           'introduced_error_reduction': 1-after/before if before else None,
                           'whole_skin_mean_change_rgb8': mean_rgb8_error(result, source, mask),
                           'unchanged_skin_mean_change_rgb8': mean_rgb8_error(result, source, unchanged),
                           'control_region_mean_change_rgb8': mean_rgb8_error(result, source, region),
                           'outside_max_error': int(delta[~mask].max(initial=0)),
                           'outside_final_mask_max_error': int(delta[~valid].max(initial=0)),
                           'protected_max_error': int(delta[protected].max(initial=0)),
                           'changed_pixels': int(np.any(delta != 0, axis=-1).sum()),
                           'input_unchanged': digest(directory / variant['image']) == variant['image_sha256']}
                    limits = plan['gates']
                    row['gates'] = {'outside_and_protected': row['outside_max_error'] == row['outside_final_mask_max_error'] == row['protected_max_error'] == 0,
                                    'unchanged_skin': row['unchanged_skin_mean_change_rgb8'] <= limits['each_unchanged_skin_mean_change_max_rgb8']}
                    if variant['id'] == 'neutral-shadow':
                        row['gates']['shadow_correction'] = row['introduced_error_reduction'] >= limits['each_shadow_region_error_reduction_min']
                    elif variant['id'] == 'identity':
                        row['gates']['identity'] = row['whole_skin_mean_change_rgb8'] <= limits['each_identity_editable_mean_change_max_rgb8']
                    else:
                        row['gates']['color_preservation'] = row['control_region_mean_change_rgb8'] <= limits['each_color_control_region_mean_change_max_rgb8']
                    row['passed'] = all(row['gates'].values())
                    report['rows'].append(row)
                    (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
                    print(json.dumps({name: row[name] for name in ('id', 'introduced_error_reduction', 'whole_skin_mean_change_rgb8', 'control_region_mean_change_rgb8', 'gates')}), flush=True)
    finally:
        if faces is not None:
            faces.close()
        socket.socket.connect = connect
    report['passed_by_method'] = {method: all(row['passed'] for row in report['rows'] if row['method'] == method) for method in plan['methods']}
    report['completed'] = True
    (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    cells = []
    for row in report['rows']:
        cells.append('<h2>' + html.escape(row['id']) + '</h2><div class="row">')
        for name in ('input', 'result', 'target', 'field'):
            preview = row['id'] + '/' + name + '-preview.png'
            original = row['id'] + '/' + (name + '.png' if name != 'field' else 'fields.npy')
            cells.append(f'<figure><a href="{original}"><img src="{preview}"></a><figcaption>{name}</figcaption></figure>')
        cells.append('</div>')
    (output / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Intrinsic Dodge &amp; Burn</title>'
        '<style>body{background:#17191d;color:#eee;font:16px sans-serif;padding:24px}.row{display:flex;gap:8px}'
        'figure{margin:0;flex:1;min-width:0}img{width:100%}figcaption{text-align:center}</style>'
        '<h1>Intrinsic Dodge &amp; Burn — correction research</h1><p>NASA engineering inputs, synthetic interventions. '
        'Targets are used only for evaluation. Orange field: brighten; blue: darken; grey: zero. '
        'Identity inputs are preservation controls, not expert retouched targets.</p>' + ''.join(cells), encoding='utf-8')
    print(json.dumps({'report_sha256': digest(output / 'report.json'), 'passed_by_method': report['passed_by_method']}))


if __name__ == '__main__':
    benchmark()
