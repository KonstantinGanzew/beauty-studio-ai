"""Verify recorded native-hair runs and summarize component evidence without production promotion."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from beautystudio.imaging import load_rgb
from beautystudio.model_store import ROOT, digest
from training.trimap_matting import MODEL_SHA256


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def summarize(output):
    artifacts = ROOT / '.artifacts'
    cases = []
    names = ('native-hair-rgb16-v2', 'native-hair-rgb8-v2', 'native-hair-second-v2')
    sources = (artifacts / 'rgb16-highres/input.png', artifacts / 'photometric-highres/validation/source.png',
               artifacts / 'segmentation-fixtures/NHQ202009150002/source.png')
    for name, source_path in zip(names, sources, strict=True):
        directory = artifacts / name
        report = read(directory / 'report.json')
        if report['source_sha256'] != digest(source_path) or report['vitmatte_sha256'] != MODEL_SHA256:
            raise ValueError('Native source/model provenance mismatch.')
        for path, sha in report['source_hashes_at_run'].items():
            if digest(ROOT / path) != sha:
                raise ValueError('Native evaluation source changed since its run.')
        source = load_rgb(source_path)[0]
        x0, y0, x1, y1 = report['bounds']
        source = source[y0:y1, x0:x1]
        result = load_rgb(directory / 'experimental-effect.png')[0]
        mask, trimap = np.asarray(Image.open(directory / 'proposal-mask.png')), np.asarray(Image.open(directory / 'trimap.png'))
        if not np.array_equal(source[mask == 0], result[mask == 0]):
            raise ValueError('Saved effect changed pixels outside its mask.')
        if np.any(mask[trimap != 128]):
            raise ValueError('Known trimap region was proposed for removal.')
        with np.load(directory / 'native-probabilities.npz', allow_pickle=False) as arrays:
            alpha = arrays['alpha']
            if np.any(alpha[trimap == 0] != 0) or np.any(alpha[trimap == 255] != 1):
                raise ValueError('Known trimap values changed.')
        report['saved_effect_verified_outside_mask_exact'] = True
        report['saved_known_trimap_verified_exact'] = True
        cases.append(report)
    a, b = [artifacts / name for name in names[:2]]
    with np.load(a / 'native-probabilities.npz') as first, np.load(b / 'native-probabilities.npz') as second:
        exact = all(np.array_equal(first[key], second[key]) for key in ('alpha', 'coarse'))
    exact = exact and (a / 'proposal-mask.png').read_bytes() == (b / 'proposal-mask.png').read_bytes()
    if not exact:
        raise ValueError('Equivalent RGB8/16 analyses differed.')
    controls = read(artifacts / 'native-hair-controls-v2/report.json')
    plan = read(artifacts / 'native-hair-controls-v2/plan.json')
    if digest(artifacts / 'native-hair-controls-v2/plan.json') != controls['plan_sha256']:
        raise ValueError('Controlled protocol changed.')
    for path, sha in plan['source_hashes'].items():
        if digest(ROOT / path) != sha:
            raise ValueError('Controlled evaluation source changed.')
    additional = []
    for row in controls['cases']:
        folder = artifacts / 'native-hair-controls-v2'
        target = np.asarray(Image.open(folder / (row['name'] + '-target.png')))
        original = np.asarray(Image.open(folder / (row['name'] + '-source.png')))
        result = np.asarray(Image.open(folder / (row['name'] + '-result.png')))
        selected = np.asarray(Image.open(folder / (row['name'] + '-mask.png'))) > 0
        changed = np.any(original != target, axis=2)
        context = selected & ~changed
        error = np.abs(result.astype(np.float32) - target)
        if not np.array_equal(original[~selected], result[~selected]):
            raise ValueError('Controlled result changed outside selected region.')
        additional.append({'name': row['name'], 'selected_context_mean_absolute_error_rgb8':
                           float(error[context].mean()) if context.any() else 0,
                           'selected_context_max_absolute_error_rgb8': int(error[context].max()) if context.any() else 0})
    runtime = read(artifacts / 'native-hair-runtime-v1/report.json')
    if runtime['vitmatte_sha256'] != MODEL_SHA256:
        raise ValueError('Runtime model mismatch.')
    previous = read(artifacts / 'native-hair-controls-v1/report.json')
    frozen = read(artifacts / 'native-hair-protocol-v1/source-manifest.json')
    for path, sha in frozen.items():
        if digest(artifacts / 'native-hair-protocol-v1/source-snapshot' / path) != sha:
            raise ValueError('Historical v1 source snapshot changed.')
    comparison = []
    for before, after in zip(previous['cases'], controls['cases'], strict=True):
        if before['name'] != after['name'] or before['true_changed_pixels'] != after['true_changed_pixels']:
            raise ValueError('Controlled v1/v2 cases do not match.')
        comparison.append({'name': after['name'], 'v1_selected_context': before['other_selected'],
                           'v2_selected_context': after['other_selected'],
                           'v1_result_mae_all': before['result_mae_all'], 'v2_result_mae_all': after['result_mae_all'],
                           'input_mae_all': after['input_mae_all']})
    report = {'protocol': 'native-hair-research-summary-v2', 'checked_on': '2026-12-22',
              'high_resolution_cases': cases, 'rgb8_rgb16_alpha_and_proposals_exact': exact,
              'runtime': runtime, 'controlled_plan': plan, 'controlled_results': controls,
              'selected_context_errors': additional,
              'compositing_comparison': comparison,
              'rgb16_fixture_note': 'Constructed from the same NASA RGB8 source; not an independent RAW portrait.',
              'finding': 'Native neural alpha and masked reconstruction execute locally. Separating repair context '
              'from alpha-supported compositing reduces selected background and controlled target error. '
              'Controlled synthetic strands improve against known targets, but selected context still changes and intentional curls may be selected. '
              'Geometric proposals do not establish which real hairs should be removed.',
              'training_performed': False, 'professional_quality_verified': False, 'production_enabled': False}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'native_runs': len(cases), 'controlled_cases': len(controls['cases']),
                      'rgb8_rgb16_alpha_and_proposals_exact': exact, 'saved_effects_outside_mask_exact': True,
                      'selected_context_errors': additional, 'production_enabled': False}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    summarize(parser.parse_args().output)
