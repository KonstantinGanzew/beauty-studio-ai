"""Pin two published body models and prepare a bounded native-pixel diagnostic."""
import argparse
import json
import urllib.request

import cv2
import numpy as np
from PIL import Image

from beautystudio.model_store import ROOT, digest
from training.data import read_rgb
from training.partial_skin import load
from training.photometric_pairs import corrupt
from training.skin_context import context_window

MODELS = {'body_neutral_gray': 'dodge_burn', 'body_skin_unify': 'skin_tone'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2)


def assets():
    inventory = read(ROOT / '.artifacts/pixelmaster-inventory-v2/report.json')
    references = read(ROOT / '.artifacts/pixelmaster-inventory-v2/body-references.json')
    old = read(ROOT / 'data/examples/pixelmaster-assets-v1.json')
    assert inventory['revision'] == old['revision']
    output = ROOT / '.artifacts/pixelmaster-body-v1/models'
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for name in MODELS:
        filename = 'ml/exports/retouch/' + name + '.onnx'
        row = next(item for item in inventory['files'] if item['rfilename'] == filename)
        meta_source = ROOT / '.artifacts/pixelmaster-inventory-v2' / (name + '-export.json')
        meta_reference = next(item for item in references if item['path'] == meta_source.name)
        assert digest(meta_source) == meta_reference['sha256']
        metadata = read(meta_source)
        assert metadata['onnx_sha256'] == row['lfs']['sha256'] and metadata['onnx_bytes'] == row['size']
        url = f'https://huggingface.co/chocotan2026/pixelmaster/resolve/{inventory["revision"]}/{filename}?download=true'
        request = urllib.request.Request(url, headers={'User-Agent': 'BeautyStudioAI-source-audit/1.0'})
        path = output / (name + '.onnx')
        with urllib.request.urlopen(request, timeout=60) as response, path.open('xb') as stream:
            count = 0
            while chunk := response.read(1024 * 1024):
                count += len(chunk)
                if count > row['size']:
                    raise ValueError('Weight download exceeded the pinned size.')
                stream.write(chunk)
        assert path.stat().st_size == row['size'] and digest(path) == metadata['onnx_sha256']
        with (output / (name + '.onnx.export.json')).open('xb') as stream:
            stream.write(meta_source.read_bytes())
        rows.append({'name': name, 'module': MODELS[name], 'path': path.relative_to(ROOT).as_posix(),
                     'url': url, 'bytes': row['size'], 'sha256': digest(path),
                     'metadata': (output / (name + '.onnx.export.json')).relative_to(ROOT).as_posix(),
                     'metadata_sha256': digest(meta_source)})
    catalog = {'protocol': 'body-photometric-assets-v1', 'repository': old['repository'], 'revision': old['revision'],
               'code_revision_read_only': old['code_revision'], 'assets': rows, 'references': references,
               'inventory_report': '.artifacts/pixelmaster-inventory-v2/report.json',
               'inventory_sha256': digest(ROOT / '.artifacts/pixelmaster-inventory-v2/report.json'),
               'model_card_url': old['assets'][0]['url'], 'model_card_sha256': old['assets'][0]['sha256'],
               'published_weight_license': 'GPL-3.0-or-later', 'training_data_rights_verified': False,
               'professional_targets_verified': False, 'upstream_code_executed': False, 'production_enabled': False}
    destination = ROOT / 'data/examples/body-photometric-assets-v1.json'
    save(destination, catalog)
    print(json.dumps({'catalog': destination.relative_to(ROOT).as_posix(), 'sha256': digest(destination),
                      'weight_bytes': sum(row['bytes'] for row in rows)}))


def data():
    manifest = ROOT / 'data/local/scin-partial-training-v2/manifest.json'
    source_report = ROOT / 'runs/scin-semantic-restrictions-v1/report.json'
    semantic = read(source_report)
    _, samples = load(manifest, allow_drafts=True)
    output = ROOT / 'data/local/body-photometric-v1'
    output.mkdir(exist_ok=False)
    rows, skipped = [], []
    for row, rgb, _ in sorted(samples, key=lambda value: value[0]['id']):
        maps_path = source_report.parent / (row['id'] + '-maps.npz')
        assert digest(maps_path) == semantic['files_sha256'][maps_path.name]
        with np.load(maps_path, allow_pickle=False) as archive:
            body = archive['body'] >= .55
        body = cv2.erode(body.astype(np.uint8), np.ones((5, 5), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        editable = np.pad(body, ((64, 64), (64, 64)), constant_values=False)
        distance = cv2.distanceTransform(editable.astype(np.uint8), cv2.DIST_L2, 5)
        if int(body.sum()) < 4096 or distance.max() < 512 * .02:
            skipped.append({'id': row['id'], 'body_pixels': int(body.sum()), 'reason': 'Insufficient body mask or interior for a defined synthetic perturbation.'})
            continue
        original = ROOT / row['source_image']
        assert digest(original) == row['source_image_sha256']
        target, geometry = context_window(read_rgb(original), row['origin_xy'], 'source', 64)
        np.testing.assert_array_equal(target[64:448, 64:448], rgb)
        assert target.shape == (512, 512, 3)
        prefix = output / row['id']
        prefix.mkdir()
        Image.fromarray(target).save(prefix / 'target.png')
        Image.fromarray(editable.astype(np.uint8) * 255).save(prefix / 'mask.png')
        inputs = []
        for module in ('skin_tone', 'dodge_burn'):
            for sign in (-1, 1):
                source, parameters = corrupt(target, editable, module, seed=20261222, sign=sign)
                assert np.any(source != target)
                filename = module + ('-negative.png' if sign < 0 else '-positive.png')
                Image.fromarray(source).save(prefix / filename)
                inputs.append({'module': module, 'file': filename, 'parameters': parameters})
        rows.append({'id': row['id'], 'case_id': row['case_id'], 'source_image': row['source_image'],
                     'source_image_sha256': row['source_image_sha256'], 'origin_xy': row['origin_xy'],
                     'geometry': geometry, 'body_pixels': int(body.sum()), 'body_map_sha256': digest(maps_path),
                     'inputs': inputs, 'files_sha256': {path.name: digest(path) for path in prefix.iterdir()}})
    if not rows:
        raise ValueError('No eligible body-region inputs.')
    plan = {'protocol': 'body-photometric-native-v1', 'data': output.relative_to(ROOT).as_posix(), 'cases': rows,
            'skipped': skipped, 'catalog': 'data/examples/body-photometric-assets-v1.json',
            'catalog_sha256': digest(ROOT / 'data/examples/body-photometric-assets-v1.json'),
            'manifest': manifest.relative_to(ROOT).as_posix(), 'manifest_sha256': digest(manifest),
            'semantic_report': source_report.relative_to(ROOT).as_posix(), 'semantic_report_sha256': digest(source_report),
            'inference': 'Native 512px context window; no photo resize. Binary mask: central 384px body probability >= .55, eroded 2px, zero elsewhere. Raw network RGB endpoint is clipped and quantized once at full strength with exact outside protection.',
            'variants': ['identity', 'negative', 'positive'], 'models': MODELS, 'strength': 1.,
            'cpu_gpu_max_absolute_tolerance': .001,
            'selection': 'All 20 existing SCIN cases considered; retain all with >=4096 body-mask pixels and sufficient interior. Selection uses source masks only, never candidate model outputs.',
            'gates': {'correction_improvement_min': .1, 'identity_mean_change_max_rgb8': .5,
                      'identity_worst_mean_change_max_rgb8': 1., 'outside_max_change_rgb8': 0},
            'limitations': 'Sparse SCIN development photographs, neural body masks and synthetic paired perturbations. Not expert Beauty targets; source controls may need real retouching. Published model training overlap is unknown. No training or reserved-test access.',
            'production_enabled': False, 'professional_quality_verified': False,
            'code_sha256': {name: digest(ROOT / name) for name in (
                'scripts/prepare_body_photometric.py', 'scripts/evaluate_body_photometric.py',
                'training/body_photometric_candidate.py', 'training/pixelmaster_candidate.py',
                'training/photometric_pairs.py', 'training/skin_context.py', 'beautystudio/photometric.py')}}
    destination = ROOT / 'data/examples/body-photometric-plan-v1.json'
    save(destination, plan)
    print(json.dumps({'plan': destination.relative_to(ROOT).as_posix(), 'cases': len(rows), 'skipped': len(skipped),
                      'sha256': digest(destination)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('assets', 'data'))
    args = parser.parse_args()
    (assets if args.action == 'assets' else data)()
