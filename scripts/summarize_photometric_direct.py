"""Audit completed direct-loss experiments against their frozen plan, without test inference."""
import argparse
import json
from pathlib import Path

from beautystudio.model_store import digest
from scripts.summarize_photometric_pilots import summarize_run


def completed_run(directory, planned, architecture):
    import torch

    summary = summarize_run(directory)
    if (summary['architecture'] != architecture or summary['settings'] != planned['settings']
            or summary['dataset_fingerprint'] != planned['dataset_fingerprint']):
        raise ValueError('Run differs from the frozen architecture, settings or data.')
    count = summary['epochs_completed']
    stopped = summary['termination_record']
    if count != planned['epochs'] and not (
            0 < count < planned['epochs'] and stopped
            and stopped['matches_last_completed_epoch'] and stopped['planned_epochs'] == planned['epochs']):
        raise ValueError('Run is not complete and has no valid divergence termination.')
    history = json.loads((directory / 'history.json').read_text(encoding='utf-8'))
    last = torch.load(directory / 'last.pt', map_location='cpu', weights_only=True)
    if (last['epoch'] + 1 != count or last['history'] != history
            or last['settings'] != planned['settings'] or last['architecture'] != architecture
            or last['data_audit']['fingerprint'] != planned['dataset_fingerprint']):
        raise ValueError('Final checkpoint and recorded history disagree.')
    return {**summary, 'planned_epochs': planned['epochs'],
            'history_sha256': digest(directory / 'history.json'),
            'last_checkpoint_sha256': digest(directory / 'last.pt')}


def summarize(plan_path, capacity_path, output, root=Path('.')):
    if output.exists():
        raise ValueError('Use a new report path.')
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    if plan['protocol'] != 'photometric-local-direct-v1':
        raise ValueError('Unsupported experiment plan.')
    for path, checksum in plan['source_hashes'].items():
        if digest(root / path) != checksum:
            raise ValueError('Frozen training source changed: ' + path)
    results = []
    for run in plan['runs']:
        for path, expected in (
                (root / run['manifest'], run['manifest_sha256']),
                (root / run['baseline'] / 'history.json', run['baseline_history_sha256']),
                (root / run['baseline'] / 'best.pt', run['baseline_checkpoint_sha256'])):
            if digest(path) != expected:
                raise ValueError('Frozen dataset or baseline changed: ' + str(path))
        current = completed_run(root / run['output'], run, plan['architecture'])
        baseline = summarize_run(root / run['baseline'])
        baseline_settings = {key: value for key, value in baseline['settings'].items() if key != 'loss'}
        candidate_settings = {key: value for key, value in current['settings'].items() if key != 'loss'}
        if (baseline_settings != candidate_settings or baseline['architecture'] != current['architecture']
                or baseline['dataset_fingerprint'] != current['dataset_fingerprint']):
            raise ValueError('More than the declared training loss differs from baseline.')
        results.append({'module': run['module'], 'baseline': baseline, 'candidate': current})
    capacity = json.loads(capacity_path.read_text(encoding='utf-8'))
    if (capacity.get('protocol') != 'photometric-oracle-capacity-v1:'
            or capacity.get('learned_prediction') is not False
            or capacity.get('reference_access_required') is not True
            or capacity.get('test_inference_used') is not False
            or capacity['source_sha256'] != digest(root / 'scripts/audit_photometric_capacity.py')
            or {row['sha256'] for row in capacity['manifests']} != {row['manifest_sha256'] for row in plan['runs']}):
        raise ValueError('Capacity diagnostic provenance does not match the experiment.')
    report = {'protocol': 'photometric-local-direct-results-v1',
              'plan_sha256': digest(plan_path), 'source_sha256': digest(Path(__file__)),
              'source_hashes': plan['source_hashes'], 'runs': results,
              'capacity_diagnostic': {'report_sha256': digest(capacity_path),
                                      'reference_access_required': True, 'learned_prediction': False,
                                      'selection': capacity['selection'], 'summary': capacity['summary']},
              'new_photos_downloaded': False, 'test_inference_performed': False,
              'professional_quality_verified': False, 'production_enabled': False,
              'limitation': 'Synthetic targets on unretouched portraits. Oracle results require target access and are not prediction quality.'}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'report': str(output), 'runs': len(results),
                      'candidate_component_passes': sum(row['candidate']['validation_component']['synthetic_component_check'] == 'pass'
                                                       for row in results), 'production_enabled': False}))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--capacity', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    summarize(args.plan, args.capacity, args.output)
