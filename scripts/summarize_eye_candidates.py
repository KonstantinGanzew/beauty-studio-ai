"""Collect eye-model validation and runtime evidence without claiming sclera accuracy."""
import argparse
import json
from pathlib import Path

from beautystudio.model_store import digest
from scripts.evaluate_eye_support import THRESHOLDS, VARIANTS, aggregate


def collect(before, gated, runtimes, output):
    if output.exists():
        raise ValueError('Keep previous summaries; choose a new output file.')
    first, second = [json.loads(path.read_text(encoding='utf-8')) for path in (before, gated)]
    if (first['protocol'] != 'eye-opening-validation-v1' or second['protocol'] != 'eye-opening-validation-v2'
            or first['manifest_sha256'] != second['manifest_sha256'] or first['models'] != second['models']
            or first['baseline_sha256'] != second['baseline_sha256']
            or [row['id'] for row in first['per_image']] != [row['id'] for row in second['per_image']]):
        raise ValueError('Validation reports do not describe the same inputs and models.')
    for data in (first, second):
        if (data['split'] != 'validation' or data['images'] != 32 or len(data['per_image']) != 32
                or data['test_inference_used'] is not False or data['production_enabled'] is not False):
            raise ValueError('Expected validation-only research results.')
        for name in (*[row[0] for row in VARIANTS], 'easyportrait-full-frame'):
            rows = [row['variants'][name] for row in data['per_image']]
            for threshold in THRESHOLDS:
                if aggregate([row['opening'][str(threshold)] for row in rows]) != data['summary'][name]['opening'][str(threshold)]:
                    raise ValueError('Opening aggregate does not match individual measurements.')
            if name != 'easyportrait-full-frame':
                if aggregate([row['candidate_inside_whole_eye_only'] for row in rows]) != data['summary'][name]['candidate_inside_whole_eye_only']:
                    raise ValueError('Support aggregate does not match individual measurements.')
    runtime = [json.loads(path.read_text(encoding='utf-8')) for path in runtimes]
    if {row['kind'] for row in runtime} != {'eyelid', 'iris'} or len(runtime) != 2:
        raise ValueError('Both eye models require runtime reports.')
    for row in runtime:
        if row['model_sha256'] != second['models'][row['kind']] or row['production_enabled'] is not False:
            raise ValueError('Runtime report describes a different model.')
    sources = ['training/eye_deeplab.py', 'training/eye_deeplab_export.py', 'training/eye_candidate.py',
               'training/eye_regions.py', 'training/eye_support.py', 'scripts/evaluate_eye_support.py']
    result = {'protocol': 'eye-candidate-summary-v1', 'validation_images': 32,
              'manifest_sha256': first['manifest_sha256'], 'models': first['models'],
              'baseline_sha256': first['baseline_sha256'], 'dataset_attribution': first['dataset_attribution'],
              'ungated_validation': first['summary'], 'semantic_gated_validation': second['summary'],
              'input_report_sha256': {'ungated': digest(before), 'gated': digest(gated)},
              'runtime': runtime, 'source_hashes_at_report_assembly': {name: digest(Path(name)) for name in sources},
              'test_inference_used': False, 'professional_quality_evaluated': False, 'production_enabled': False,
              'matlab_runtime_equivalence_verified': False,
              'sclera_ground_truth_available': False, 'vessel_ground_truth_available': False,
              'limitation': 'Containment inside whole-eye annotation is not sclera precision or vessel-removal quality.'}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'report': output.name, 'validation_images': 32, 'runtime_models': len(runtime),
                      'production_enabled': False}))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--gated', type=Path, required=True)
    parser.add_argument('--runtime', type=Path, nargs=2, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    collect(args.before, args.gated, args.runtime, args.output)
