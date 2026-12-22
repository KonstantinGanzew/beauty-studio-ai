"""Collect reproducible six-class eye research results without photographs or weights."""
import argparse
import json
from pathlib import Path

from beautystudio.model_store import digest
from scripts.evaluate_eye_support import aggregate


def collect(args):
    paths = {'validation': args.validation / 'report.json', 'runtime': args.runtime / 'report.json',
             'rgb16_review': args.rgb16_review / 'report.json', 'point_review': args.point_review / 'report.json',
             'model_card': args.model_dir / 'model-card.json'}
    values = {key: json.loads(path.read_text(encoding='utf-8')) for key, path in paths.items()}
    validation, card = values['validation'], values['model_card']
    rows = validation['per_image']
    if (validation['protocol'] != 'nahass-eye-containment-validation-v1' or len(rows) != 32
            or len({row['subject_id'] for row in rows}) != 32
            or validation['test_inference_performed'] is not False or validation['production_enabled'] is not False):
        raise ValueError('Unexpected validation scope.')
    if any(digest(Path(name)) != checksum for name, checksum in validation['source_hashes_at_run'].items()):
        raise ValueError('Validation source provenance does not match the current code.')
    for key in ('opening_095', 'baseline_opening_095'):
        if aggregate([row[key] for row in rows]) != validation['summary'][key]:
            raise ValueError('Opening aggregate does not match per-image counts.')
    for key in ('raw_sclera_inside_whole_eye_only', 'candidate_inside_whole_eye_only', 'gated_candidate_inside_whole_eye_only'):
        total = aggregate([row[key] for row in rows])
        expected = {field: total[field] for field in ('tp', 'fp', 'skin_false_pixels')}
        expected['fraction_inside_whole_eye'] = total['precision']
        if expected != validation['summary'][key]:
            raise ValueError('Containment aggregate does not match per-image counts.')
    if (validation['summary']['protected_overlap'] != sum(row['protected_overlap'] for row in rows)
            or validation['summary']['images_with_gated_candidate'] != sum(row['gated_candidate_pixels'] > 0 for row in rows)):
        raise ValueError('Support aggregate mismatch.')
    model_path = args.model_dir / card['filename']
    if digest(model_path) != card['sha256'] or model_path.stat().st_size != card['bytes']:
        raise ValueError('Model bytes do not match the reports.')
    for key in ('validation', 'runtime', 'rgb16_review', 'point_review'):
        if values[key]['model_sha256'] != card['sha256'] or values[key]['production_enabled'] is not False:
            raise ValueError('Model or production scope mismatch.')
    points = values['point_review']
    if (points['expert_verified'] is not False or points['independent_test'] is not False
            or points['argmax_matches'] != sum(row['argmax_matches'] for row in points['per_point'])
            or points['controls_sha256'] != digest(Path('data/examples/eye-point-controls-v1.json'))):
        raise ValueError('Point controls must retain their non-expert provenance.')
    report = {'protocol': 'nahass-periorbital-research-summary-v1', 'validation_images': 32,
              'manifest_sha256': validation['manifest_sha256'], 'baseline_sha256': validation['baseline_sha256'],
              'model': card, 'validation': validation['summary'], 'runtime': values['runtime'],
              'rgb16_review': values['rgb16_review'], 'point_controls': points,
              'source_hashes_at_validation': validation['source_hashes_at_run'],
              'input_report_sha256': {key: digest(path) for key, path in paths.items()},
              'training_performed': False, 'test_inference_performed': False,
              'expert_sclera_labels_available': False, 'vessel_labels_available': False,
              'sclera_segmentation_accuracy_measured': False, 'rgb_processing_performed': False,
              'professional_quality_evaluated': False, 'production_enabled': False,
              'limitation': 'Whole-eye containment and 27 non-expert unblinded point controls do not establish '
              'sclera boundary accuracy, vessel detection, or professional retouch quality.'}
    if args.output.exists():
        raise ValueError('Use a new report path.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'report': str(args.output), 'validation_images': 32, 'points': points['points'],
                      'production_enabled': False}))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('validation', 'runtime', 'model-dir', 'rgb16-review', 'point-review', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    collect(parser.parse_args())
