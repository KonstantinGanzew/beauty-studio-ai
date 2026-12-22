"""Freeze two existing NASA engineering portraits and interventions before inference."""
import json

import cv2
import numpy as np
from PIL import Image

from beautystudio.imaging import load_mask, load_rgb, save_rgb
from beautystudio.model_store import ROOT, digest
from scripts.download_marigold_research import CATALOG, CATALOG_SHA
from training.intrinsic_controls import control_field, intervene


def prepare():
    destination = ROOT / '.artifacts/intrinsic-controls-v1'
    destination.mkdir(exist_ok=False)
    prior = ROOT / 'data/examples/retouchformer-face-scale-plan-v1.json'
    previous = json.loads(prior.read_text(encoding='utf-8'))
    if digest(CATALOG) != CATALOG_SHA:
        raise ValueError('Model asset catalog changed.')
    rows = []
    for row in previous['samples']:
        directory = ROOT / row['directory']
        for name, checksum in row['files_sha256'].items():
            if digest(directory / name) != checksum:
                raise ValueError('Existing engineering crop or masks changed.')
        source, profile = load_rgb(directory / 'source.png')
        mask = load_mask(directory / 'mask.png', source.shape[:2]) >= 153
        protected = load_mask(directory / 'protected.png', source.shape[:2]) > 0
        mask &= ~protected
        source = cv2.resize(source.astype(np.float32) / 255, (768, 768), interpolation=cv2.INTER_AREA)
        source = np.round(source * 65535).astype(np.uint16)
        mask = cv2.resize(mask.astype(np.uint8), (768, 768), interpolation=cv2.INTER_NEAREST) > 0
        output = destination / row['id']
        output.mkdir()
        Image.fromarray(mask.astype(np.uint8) * 255).save(output / 'mask.png')
        variants = []
        for variant in ('identity', 'neutral-shadow', 'red-chroma'):
            field = control_field(mask, variant)
            pixels = np.round(intervene(source.astype(np.float32) / 65535, field) * 65535).astype(np.uint16)
            pixels[np.all(field == 0, axis=-1)] = source[np.all(field == 0, axis=-1)]
            save_rgb(output / f'{variant}.png', pixels, profile)
            np.save(output / f'{variant}-field.npy', field, allow_pickle=False)
            variants.append({'id': variant, 'image': f'{variant}.png', 'field': f'{variant}-field.npy',
                             'image_sha256': digest(output / f'{variant}.png'),
                             'field_sha256': digest(output / f'{variant}-field.npy')})
        rows.append({'id': row['id'], 'directory': output.relative_to(ROOT).as_posix(),
                     'source': row, 'mask_sha256': digest(output / 'mask.png'), 'variants': variants})
    plan = {'protocol': 'marigold-intrinsic-controls-v1', 'catalog_sha256': CATALOG_SHA,
            'previous_face_plan_sha256': digest(prior), 'samples': rows,
            'resolution': 768, 'steps': 4, 'ensemble_size': 1, 'seed': 42,
            'dtype': 'RGB16 encoding of resized RGB8 engineering photographs; not RAW',
            'scope': 'Diagnostic paired response of pretrained intrinsic decomposition; no retouch output.',
            'expected_response': {'neutral-shadow': 'shading', 'red-chroma': 'albedo'},
            'diagnostic_gates': {'target_relative_mae_max': .5, 'target_projection_range': [.5, 1.5],
                                 'other_component_relative_response_max': .5},
            'ambiguity': 'Single-image color/light separation is underdetermined. The interventions are known pixel gains, not independently measured physical albedo or lighting.',
            'gauge': 'Subtract per-channel median log2 response on unchanged skin; record offsets.',
            'repeat': 'Repeat first identity with same seed on CUDA; separate RGB16 256-pixel CPU/fallback diagnostic.',
            'training_allowed': False, 'reserved_test_inference_allowed': False,
            'production_enabled': False, 'professional_quality_claim_allowed': False}
    path = ROOT / 'data/examples/intrinsic-controls-plan-v1.json'
    with path.open('x', encoding='utf-8') as stream:
        json.dump(plan, stream, indent=2)
    print(json.dumps({'plan_sha256': digest(path), 'portraits': len(rows), 'inference_inputs': 6}))


if __name__ == '__main__':
    prepare()
