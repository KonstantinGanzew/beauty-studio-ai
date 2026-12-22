"""Compare native patches with a whole-face neural residual on frozen controls."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import socket
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

from beautystudio.context_retouch import context_retouch
from beautystudio.imaging import load_mask, load_rgb, outside_mask_error, save_rgb, thumbnail
from beautystudio.model_store import ROOT, digest
from beautystudio.retouch_tiling import native_retouch
from training.retouch_scale_controls import gradient_error, scaled_spots
from training.retouchformer_reference import CATALOG


def mean_error(first, second, mask):
    return float(np.abs(first.astype(np.float32)-second)[mask].mean()) if mask.any() else 0.


def benchmark(args):
    import torch
    from training.retouchformer_native import RetouchFormerNative

    if args.output.exists():
        raise ValueError('Use a new study directory.')
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    if plan['protocol'] != 'retouchformer-face-scale-v1' or digest(CATALOG) != plan['catalog_sha256']:
        raise ValueError('Unsupported protocol or model catalog changed.')
    for sample in plan['samples']:
        if digest(ROOT / sample['original']) != sample['original_sha256']:
            raise ValueError('Original portrait changed.')
        for name, checksum in sample['files_sha256'].items():
            if digest(ROOT / sample['directory'] / name) != checksum:
                raise ValueError('Frozen face crop or mask changed.')
    args.output.mkdir(parents=True)
    torch.manual_seed(plan['seed'])
    torch.set_num_threads(2)
    attempts, connection = [], socket.socket.connect
    def deny_network(instance, address):
        attempts.append(str(address[0]))
        raise RuntimeError('Network disabled during local study.')
    socket.socket.connect = deny_network
    model, rows, sections = None, [], []
    try:
        model = RetouchFormerNative(args.model_dir, args.device)
        for sample in plan['samples']:
            directory = ROOT / sample['directory']
            target, profile = load_rgb(directory / 'source.png')
            mask = load_mask(directory / 'mask.png', target.shape[:2])
            protected = load_mask(directory / 'protected.png', target.shape[:2])
            if np.any(mask[protected > 0]) or np.any((mask != 0) & (mask != 255)):
                raise ValueError('This protocol requires a binary, protected skin mask.')
            skin = mask > 0
            seed = int.from_bytes(hashlib.sha256((sample['id']+str(plan['seed'])).encode()).digest()[:4], 'little')
            for control in plan['controls']:
                name = sample['id']+'-'+control['variant']+'-'+str(control['radius_scale'])
                destination = args.output / name
                destination.mkdir()
                source, introduced, spots = scaled_spots(target, skin, control['variant'], control['radius_scale'], seed)
                save_rgb(destination / 'target.png', target, profile)
                save_rgb(destination / 'input.png', source, profile)
                Image.fromarray(introduced.astype(np.uint8)*255).save(destination / 'introduced.png')
                thumbnail(source, destination / 'input-view.png', profile)
                before = mean_error(source, target, introduced)
                results = []
                for method in plan['methods']:
                    started = time.perf_counter()
                    processor = native_retouch if method == 'native-tiles' else context_retouch
                    applied, effect, inference = processor(model, source, mask, 1.)
                    seconds = time.perf_counter()-started
                    after = mean_error(applied, target, introduced)
                    outside = outside_mask_error(applied, source, mask)
                    protected_error = int(np.abs(applied.astype(np.int16)-source.astype(np.int16))[protected > 0].max(initial=0))
                    if outside or protected_error:
                        raise ValueError('Correction escaped permitted skin support.')
                    save_rgb(destination / (method+'.png'), applied, profile)
                    thumbnail(applied, destination / (method+'-view.png'), profile)
                    delta = np.clip(np.abs(applied.astype(np.int16)-target.astype(np.int16))*8, 0, 255).astype(np.uint8)
                    thumbnail(delta, destination / (method+'-error-view.png'))
                    row = {'source': sample['id'], 'control': control, 'method': method, 'directory': name,
                           'introduced_pixels': int(introduced.sum()), 'spots': spots,
                           'introduced_mae_before': before, 'introduced_mae_after': after,
                           'introduced_error_reduction': 1-after/before if before else None,
                           'identity_or_unchanged_skin_mae': mean_error(applied, target, skin & ~introduced),
                           'mean_skin_change': mean_error(applied, source, skin),
                           'unchanged_gradient_mae': gradient_error(applied, target, skin & ~introduced),
                           'outside_max_error': outside, 'protected_max_error': protected_error,
                           'inference': inference, 'seconds': seconds,
                           'result_sha256': digest(destination / (method+'.png'))}
                    rows.append(row)
                    results.append(applied)
                    print(json.dumps({key: row[key] for key in ('directory', 'method', 'introduced_error_reduction', 'identity_or_unchanged_skin_mae', 'seconds')}), flush=True)
                    del effect, delta
                # The inspection region is inherited from the earlier native study,
                # not selected using these outputs: full-photo coordinate (2300,800).
                left, top = 2300-sample['origin_xy'][0], 800-sample['origin_xy'][1]
                bounds = np.s_[top:top+512, left:left+512]
                sheet = Image.new('RGB', (2048, 540), '#181a20')
                draw = ImageDraw.Draw(sheet)
                for column, (label, values) in enumerate(zip(('original', 'artificial input', *plan['methods']), (target, source, *results))):
                    sheet.paste(Image.fromarray(values[bounds]), (512*column, 28))
                    draw.text((column*512+6, 7), label, fill='white')
                sheet.save(destination / 'native-comparison.png')
                sections.append(f'<section><h2>{html.escape(name)}</h2><div class="row">'+''.join(
                    f'<figure><figcaption>{label}</figcaption><a href="{name}/{label}.png"><img src="{name}/{label}-view.png" alt="{label}"></a></figure>'
                    for label in ('input', *plan['methods']))+f'</div><a href="{name}/native-comparison.png">Native 512-pixel comparison</a></section>')
        device, fallback = model.device, model.fallback
    finally:
        if model:
            model.close()
        socket.socket.connect = connection
    checks, gate = {}, plan['component_gate']
    for method in plan['methods']:
        selected = [row for row in rows if row['method'] == method]
        corrected = [row for row in selected if row['introduced_pixels']]
        identity = [row for row in selected if not row['introduced_pixels']]
        statistics = {'mean_introduced_error_reduction': float(np.mean([row['introduced_error_reduction'] for row in corrected])),
                      'worst_introduced_error_reduction': min(row['introduced_error_reduction'] for row in corrected),
                      'mean_identity_change_rgb8': float(np.mean([row['mean_skin_change'] for row in identity])),
                      'worst_identity_change_rgb8': max(row['mean_skin_change'] for row in identity),
                      'mean_unchanged_skin_error_rgb8': float(np.mean([row['identity_or_unchanged_skin_mae'] for row in corrected]))}
        passed = (statistics['mean_introduced_error_reduction'] >= gate['mean_introduced_error_reduction_min']
                  and statistics['worst_introduced_error_reduction'] >= gate['each_correction_error_reduction_min']
                  and statistics['mean_identity_change_rgb8'] <= gate['mean_identity_change_max_rgb8']
                  and statistics['worst_identity_change_rgb8'] <= gate['worst_identity_change_max_rgb8']
                  and statistics['mean_unchanged_skin_error_rgb8'] <= gate['mean_unchanged_skin_error_max_rgb8'])
        checks[method] = {**statistics, 'component_check': 'pass' if passed else 'fail'}
    context = checks['face-context-residual']
    preferred = context['component_check'] == 'pass' and context['mean_introduced_error_reduction'] > checks['native-tiles']['mean_introduced_error_reduction']
    report = {'protocol': plan['protocol'], 'plan_sha256': digest(args.plan), 'catalog_sha256': digest(CATALOG),
              'device': device, 'fallback': fallback, 'rows': rows, 'checks': checks,
              'context_selection_gate_passed': preferred, 'network_attempts': attempts,
              'training_performed': False, 'reserved_test_inferred': False, 'production_enabled': False,
              'source_hashes': {name: digest(ROOT / name) for name in ('scripts/benchmark_retouchformer_face_scale.py',
                               'training/retouch_scale_controls.py', 'beautystudio/context_retouch.py', 'beautystudio/retouch_tiling.py',
                               'training/retouchformer_native.py', 'training/retouchformer_reference.py')},
              'limitation': 'Artificial defects on two known engineering portraits, not independent professional clean targets. Context resizes the inference input and residual, while original RGB is retained for output.'}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    document = '''<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; style-src 'unsafe-inline'">
<title>RetouchFormer face-scale study</title><style>body{background:#17191d;color:#eef;font:16px/1.5 system-ui;margin:24px}.row{display:flex;gap:12px}figure{width:32%;margin:0}img{width:100%}a{color:#9df}</style>
<h1>RetouchFormer: face context versus native patches</h1><p>Known artificial blemishes at two scales on two engineering portraits. Not a professional quality assessment.</p><p><a href="report.json">Numerical report</a></p>'''
    (args.output / 'index.html').write_text(document+''.join(sections), encoding='utf-8')
    print(json.dumps({'checks': checks, 'context_selection_gate_passed': preferred}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=ROOT / 'data/examples/retouchformer-face-scale-plan-v1.json')
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--dependency-dir', type=Path, action='append', default=[])
    args = parser.parse_args()
    for directory in args.dependency_dir:
        sys.path.insert(0, str(directory.resolve()))
    benchmark(args)
