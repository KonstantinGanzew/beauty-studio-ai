"""Local controlled reference evaluation; artificial spots are not expert retouch targets."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import socket
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from beautystudio.model_store import ROOT, digest
from training.license_assets import copy_license_assets
from training.retouchformer_reference import CATALOG, RetouchFormerReference


def artificial_spots(target, skin, variant, seed, count=6):
    if (target.dtype != np.uint8 or target.ndim != 3 or target.shape[2] != 3
            or skin.dtype != np.bool_ or skin.shape != target.shape[:2]
            or variant not in ('identity', 'red_spots', 'bright_core') or not 1 <= count <= 12):
        raise ValueError('Expected aligned RGB8 and skin mask with a known control variant.')
    if variant == 'identity':
        return target.copy(), np.zeros(skin.shape, bool)
    rng = np.random.default_rng(seed)
    positions = np.argwhere(cv2.distanceTransform(skin.astype(np.uint8), cv2.DIST_L2, 5) > 12)
    rng.shuffle(positions)
    centers = []
    for point in positions:
        if all(np.linalg.norm(point-other) >= 25 for other in centers):
            centers.append(point)
        if len(centers) == count:
            break
    if len(centers) != count:
        raise ValueError('Insufficient interior skin for the predeclared controls.')
    yy, xx = np.mgrid[:skin.shape[0], :skin.shape[1]]
    output = target.astype(np.float64)
    for cy, cx in centers:
        radius = rng.uniform(2.2, 3.8)
        distance = (yy-cy)**2 + (xx-cx)**2
        alpha = np.exp(-distance/(2*radius**2)) * (distance <= (3*radius)**2) * skin
        alpha *= rng.uniform(.45, .70)
        output *= 1-alpha[..., None]*np.array([.05, .50, .40])
        output[..., 0] += 255*.03*alpha
        if variant == 'bright_core':
            core = .8*np.exp(-distance/(2*(radius*.45)**2))*(distance <= radius**2)*skin
            output = output*(1-core[..., None]) + np.array([240., 232., 220.])*core[..., None]
    output = np.clip(np.round(output), 0, 255).astype(np.uint8)
    output[~skin] = target[~skin]
    return output, np.any(output != target, axis=2)


def mean_error(first, second, mask):
    return float(np.abs(first.astype(np.float32)-second)[mask].mean()) if mask.any() else 0.


def benchmark(plan_path, model_directory, output, device):
    if output.exists():
        raise ValueError('Use a new empty review directory.')
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    manifest_path = ROOT / plan['manifest']
    if (plan['protocol'] != 'retouchformer-local-controlled-v1:'
            or digest(CATALOG) != plan['catalog_sha256']
            or digest(manifest_path) != plan['manifest_sha256']):
        raise ValueError('Frozen plan, model assets or source manifest changed.')
    metadata = json.loads(manifest_path.read_text(encoding='utf-8'))
    selected = []
    for planned in plan['samples']:
        row = next(row for row in metadata['samples'] if row['id'] == planned['id'])
        if row['split'] != 'validation' or row['pair_kind'] != 'identity' or row['subject_id'] != planned['subject_id']:
            raise ValueError('Only the predeclared validation identity sources may be used.')
        for key, checksum in planned['sha256'].items():
            if digest(manifest_path.parent / row[key]) != checksum:
                raise ValueError('Portrait or mask changed before the experiment.')
        selected.append(row)
    output.mkdir(parents=True)
    copy_license_assets(metadata['dataset'], manifest_path.parent, output)
    (output / 'ATTRIBUTION.json').write_text(json.dumps(metadata['dataset'], indent=2, ensure_ascii=False), encoding='utf-8')
    rows, network_attempts = [], []
    connect = socket.socket.connect

    def deny_network(instance, address):
        network_attempts.append(str(address[0]))
        raise RuntimeError('Network access is disabled during model loading and portrait inference.')

    socket.socket.connect = deny_network
    try:
        import torch
        torch.set_num_threads(2)
        torch.manual_seed(42)
        candidate = RetouchFormerReference(model_directory, device)
        for index, row in enumerate(selected):
            target = np.asarray(Image.open(manifest_path.parent / row['target']).convert('RGB'))
            editable = np.asarray(Image.open(manifest_path.parent / row['editable_mask']).convert('L')) > 127
            protected = np.asarray(Image.open(manifest_path.parent / row['protected_mask']).convert('L')) > 127
            skin = editable & ~protected
            seed = int.from_bytes(hashlib.sha256((row['subject_id']+str(plan['seed'])).encode()).digest()[:4], 'little')
            for variant in plan['variants']:
                directory = output / f'{index+1:02d}-{variant}'
                directory.mkdir()
                source, introduced = artificial_spots(target, skin, variant, seed, plan['spots'])
                started = time.perf_counter()
                raw = candidate.predict(source)
                elapsed = time.perf_counter()-started
                applied = source.copy()
                applied[skin] = raw[skin]
                delta = np.abs(applied.astype(np.int16)-source.astype(np.int16))
                before, after = mean_error(source, target, introduced), mean_error(applied, target, introduced)
                images = {'target': target, 'input': source, 'raw': raw, 'applied': applied,
                          'introduced': introduced.astype(np.uint8)*255,
                          'skin': skin.astype(np.uint8)*255,
                          'error-x8': np.clip(np.abs(applied.astype(np.int16)-target.astype(np.int16))*8, 0, 255).astype(np.uint8)}
                for name, image in images.items():
                    Image.fromarray(image).save(directory / (name+'.png'))
                metrics = {'subject_id': row['subject_id'], 'variant': variant, 'directory': directory.name,
                           'introduced_pixels': int(introduced.sum()), 'skin_pixels': int(skin.sum()),
                           'introduced_mae_before': before, 'introduced_mae_after': after,
                           'introduced_error_reduction': 1-after/before if before else None,
                           'unchanged_skin_mae': mean_error(applied, target, skin & ~introduced),
                           'mean_skin_rgb8_change': mean_error(applied, source, skin),
                           'raw_outside_mean_change': mean_error(raw, source, ~skin),
                           'outside_max_error': int(delta[~skin].max(initial=0)),
                           'protected_max_error': int(delta[protected].max(initial=0)),
                           'seconds': elapsed,
                           'files': {name+'.png': digest(directory / (name+'.png')) for name in images}}
                assert metrics['outside_max_error'] == metrics['protected_max_error'] == 0
                rows.append(metrics)
                print(json.dumps({key: metrics[key] for key in ('directory', 'introduced_error_reduction', 'mean_skin_rgb8_change', 'seconds')}), flush=True)
    finally:
        socket.socket.connect = connect
    corrections = [row for row in rows if row['variant'] != 'identity']
    identities = [row for row in rows if row['variant'] == 'identity']
    improvement = float(np.mean([row['introduced_error_reduction'] for row in corrections]))
    mean_identity = float(np.mean([row['mean_skin_rgb8_change'] for row in identities]))
    worst_identity = max(row['mean_skin_rgb8_change'] for row in identities)
    gate = plan['component_gate']
    checks = {'introduced_error_reduction': improvement >= gate['mean_introduced_region_mae_reduction_min'],
              'mean_identity_change': mean_identity <= gate['mean_identity_skin_change_max_rgb8'],
              'worst_identity_change': worst_identity <= gate['worst_identity_skin_change_max_rgb8'],
              'outside_and_protected_exact': all(row['outside_max_error'] == row['protected_max_error'] == 0 for row in rows)}
    report = {'protocol': plan['protocol'], 'plan_sha256': digest(plan_path), 'catalog_sha256': digest(CATALOG),
              'source_hashes': {p: digest(ROOT / p) for p in ('scripts/benchmark_retouchformer.py', 'training/retouchformer_reference.py')},
              'device': device, 'state_entries': candidate.state_entries, 'parameters': candidate.parameters,
              'subjects': len(selected), 'rows': rows, 'mean_introduced_error_reduction': improvement,
              'mean_identity_skin_rgb8_change': mean_identity, 'worst_identity_skin_rgb8_change': worst_identity,
              'component_checks': checks, 'component_check': 'pass' if all(checks.values()) else 'fail',
              'network_attempts': network_attempts, 'test_inference_used': False, 'optimizer_steps': 0,
              'production_enabled': False, 'professional_quality_verified': False, 'limitation': plan['limitation']}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    panels = []
    for row in rows:
        name = row['directory']
        panels.append(f'<section><h2>{html.escape(name)}</h2><div class="images">'
                      + ''.join(f'<figure><img src="{name}/{key}.png"><figcaption>{label}</figcaption></figure>'
                                for key, label in (('target', 'Original reference'), ('input', 'Input / artificial spots'),
                                                   ('applied', 'Model inside skin'), ('error-x8', 'Reference error ×8')))
                      + '</div></section>')
    document = '<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src \'self\'; style-src \'unsafe-inline\'">'
    document += '<title>RetouchFormer controlled local study</title><style>body{background:#17191d;color:#eef;font:16px sans-serif;margin:24px}.images{display:flex;flex-wrap:wrap}figure{margin:4px}img{width:280px;max-width:100%}a{color:#acd}</style>'
    document += '<h1>RetouchFormer: controlled local study</h1><p>Artificial spots on four resized validation portraits. No professional retouch reference. Not enabled in Photoshop.</p><p><a href="report.json">Metrics</a> · <a href="ATTRIBUTION.json">Attribution and dataset conditions</a></p>'
    (output / 'index.html').write_text(document+''.join(panels), encoding='utf-8')
    # A compact scientific comparison for inspecting the actual generated files.
    with Image.open(output / '01-bright_core/target.png') as example:
        patch_width, patch_height = example.size
    sheet = Image.new('RGB', (4*patch_width, len(selected)*(patch_height+24)), '#181a20')
    draw = ImageDraw.Draw(sheet)
    for index in range(len(selected)):
        for column, key in enumerate(('target', 'input', 'applied', 'error-x8')):
            image = Image.open(output / f'{index+1:02d}-bright_core' / (key+'.png')).convert('RGB')
            if image.size != (patch_width, patch_height):
                raise ValueError('Comparison requires equal patch dimensions.')
            sheet.paste(image, (column*patch_width, index*(patch_height+24)+24))
            draw.text((column*patch_width+4, index*(patch_height+24)+5), f'{index+1}: {key}', fill='white')
    sheet.save(output / 'comparison.png')
    print(json.dumps({'report': str(output / 'report.json'), 'component_check': report['component_check'],
                      'mean_introduced_error_reduction': improvement, 'network_attempts': len(network_attempts)}))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=ROOT / 'data/examples/retouchformer-control-plan-v1.json')
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--dependency-dir', type=Path, action='append', default=[])
    args = parser.parse_args()
    for path in args.dependency_dir:
        sys.path.insert(0, str(path.resolve()))
    benchmark(args.plan, args.model_dir, args.output, args.device)
