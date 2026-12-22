"""Freeze two existing face crops and a scale-comparison protocol before inference."""
import json

import numpy as np
from PIL import Image

from beautystudio.faces import FaceEngine
from beautystudio.imaging import load_mask, load_rgb, pad_tile, save_rgb
from beautystudio.model_store import ROOT, digest


def prepare():
    directory = ROOT / '.artifacts/retouchformer-face-scale-sources-v1'
    plan_path = ROOT / 'data/examples/retouchformer-face-scale-plan-v1.json'
    if directory.exists() or plan_path.exists():
        raise ValueError('Frozen face-scale plan or sources already exist.')
    previous = json.loads((ROOT / 'data/examples/retouchformer-full-image-plan-v1.json').read_text(encoding='utf-8'))
    directory.mkdir()
    engine, rows = FaceEngine(), []
    try:
        for sample in previous['samples']:
            if sample['dtype'] != 'uint8':
                continue
            source_path = ROOT / sample['input']
            if digest(source_path) != sample['sha256']:
                raise ValueError('Existing portrait changed.')
            source, profile = load_rgb(source_path)
            faces = engine.protect(source)
            if faces.accepted != 1 or faces.search_limited or faces.at_capacity or faces.rejected:
                raise ValueError('This study requires exactly one accepted face per planned source.')
            x0, y0, x1, y1 = faces.regions[0]['bounds_xyxy']
            side = max(512, int(np.ceil(max(x1-x0, y1-y0)*1.35/32))*32)
            left, top = int(np.floor((x0+x1-side)/2)), int(np.floor((y0+y1-side)/2))
            review = ROOT / sample['output']
            mask = load_mask(review / 'mask.png', source.shape[:2])
            protected = load_mask(review / 'protected.png', source.shape[:2])
            mask[protected > 0] = 0
            output = directory / sample['id']
            output.mkdir()
            save_rgb(output / 'source.png', pad_tile(source, left, top, side), profile)
            Image.fromarray(pad_tile(mask, left, top, side)).save(output / 'mask.png')
            Image.fromarray(pad_tile(protected, left, top, side)).save(output / 'protected.png')
            rows.append({'id': sample['id'], 'original': sample['input'], 'original_sha256': sample['sha256'],
                         'directory': output.relative_to(ROOT).as_posix(), 'origin_xy': [left, top], 'side': side,
                         'face_bounds_xyxy': [x0, y0, x1, y1],
                         'files_sha256': {name: digest(output / name) for name in ('source.png', 'mask.png', 'protected.png')},
                         'mask_provenance': sample['output'],
                         'limitation': 'Existing unretouched NASA engineering portrait; no expert clean target.'})
    finally:
        engine.close()
    plan = {'protocol': 'retouchformer-face-scale-v1', 'created_on': '2026-12-22',
            'hypothesis': 'Complete face context may improve controlled blemish correction relative to native 512-pixel fragments. Apply only the neural residual to original pixels to avoid replacing native texture with an upsampled face.',
            'selection': 'Both RGB8 photographs from the prior full-image protocol, no selection based on candidate output.',
            'catalog_sha256': previous['catalog_sha256'], 'samples': rows,
            'methods': ['native-tiles', 'face-context-residual'],
            'controls': [{'variant': 'identity', 'radius_scale': 1},
                         {'variant': 'red_spots', 'radius_scale': 1}, {'variant': 'bright_core', 'radius_scale': 1},
                         {'variant': 'red_spots', 'radius_scale': 3}, {'variant': 'bright_core', 'radius_scale': 3}],
            'seed': 42, 'spots': 6, 'native_radius_range': [2.2, 3.8],
            'component_gate': {'mean_introduced_error_reduction_min': .1, 'each_correction_error_reduction_min': 0,
                               'mean_identity_change_max_rgb8': .5, 'worst_identity_change_max_rgb8': 1.,
                               'mean_unchanged_skin_error_max_rgb8': .5, 'outside_and_protected_max_error': 0},
            'selection_gate': 'Context must pass every component check and improve mean introduced-region error reduction over native tiles. Passing these artificial controls is not production or professional-quality approval.',
            'training_allowed': False, 'reserved_test_inference_allowed': False, 'production_enabled': False}
    plan_path.write_text(json.dumps(plan, indent=2), encoding='utf-8')
    print(json.dumps({'plan': str(plan_path), 'sha256': digest(plan_path),
                      'crops': [{'id': row['id'], 'side': row['side'], 'origin_xy': row['origin_xy']} for row in rows]}))


if __name__ == '__main__':
    prepare()
