"""Collect hair research evidence while retaining the distinction from hair removal."""
import argparse
import json
from pathlib import Path

import numpy as np

from beautystudio.model_store import ROOT, digest
from training.hair_analysis import HAIR_SHA256, MODNET_SHA256


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def summarize(output):
    validation_dir = ROOT / '.artifacts/hair-validation-v1'
    validation = read(validation_dir / 'report.json')
    runtime = read(ROOT / '.artifacts/hair-runtime-v1/report.json')
    for report in (validation, runtime):
        if report['modnet_sha256'] != MODNET_SHA256 or report['hair_sha256'] != HAIR_SHA256:
            raise ValueError('Hair model provenance mismatch.')
    for name, sha in validation['source_hashes_at_run'].items():
        if digest(ROOT / name) != sha or digest(validation_dir / 'source-snapshot' / name) != sha:
            raise ValueError('Evaluation sources changed since the recorded run.')
    if len(validation['per_image']) != 32 or validation['test_split_read']:
        raise ValueError('Unexpected validation scope.')
    for field in ('person_alpha_05', 'person_alpha_095'):
        for key in ('tp', 'fp', 'fn'):
            if sum(r[field][key] for r in validation['per_image']) != validation['aggregates'][field][key]:
                raise ValueError('Aggregate person counts do not match per-image data.')
    for field in ('hair_05_pixels_by_semantic_class', 'contained_hair_pixels_by_semantic_class'):
        for key, value in validation['aggregates'][field].items():
            if sum(r[field][key] for r in validation['per_image']) != value:
                raise ValueError('Aggregate hair overlap counts do not match per-image data.')
    parity = []
    for region in ('full', 'detail'):
        with np.load(ROOT / '.artifacts/hair-rgb16-v2' / f'{region}-probabilities.npz') as a, \
                np.load(ROOT / '.artifacts/hair-rgb8-v1' / f'{region}-probabilities.npz') as b:
            row = {'region': region, 'person_alpha_exact': np.array_equal(a['person_alpha'], b['person_alpha']),
                   'hair_probability_exact': np.array_equal(a['hair_probability'], b['hair_probability'])}
            if not row['person_alpha_exact'] or not row['hair_probability_exact']:
                raise ValueError('Equivalent RGB8/RGB16 analysis differed.')
            parity.append(row)
    cases = [read(ROOT / '.artifacts' / name / 'report.json') for name in
             ('hair-rgb16-v2', 'hair-rgb8-v1', 'hair-second-portrait-v1')]
    report = {'protocol': 'hair-research-summary-v1', 'checked_on': '2026-12-22',
              'validation': validation, 'runtime': runtime, 'high_resolution_cases': cases,
              'rgb8_rgb16_parity': parity,
              'rgb16_fixture_note': 'NASA RGB8 photograph with constructed low bits; not a new RAW photograph or independent portrait.',
              'training_performed': False, 'stray_hair_detection': False, 'hair_removal': False,
              'hair_or_alpha_ground_truth_available': False, 'professional_quality_evaluated': False,
              'production_enabled': False,
              'finding': 'Published neural hair probability and portrait alpha run locally, including mixed DirectML/CPU. '
              'Alpha gating helps select a head detail crop but does not classify removable strands. '
              'Hair predictions overlap background and facial-skin annotations; these are not hair-specific ground truth. '
              'Specialized stray-hair detection, background restoration, and independent quality validation remain incomplete.'}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'validation_cases': 32, 'high_resolution_runs': len(cases),
                      'source_provenance_verified': True, 'production_enabled': False}))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    summarize(args.output)
