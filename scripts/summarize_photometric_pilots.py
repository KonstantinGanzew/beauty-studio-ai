"""Record all supplied training pilots, including failures, without opening test data."""
import argparse
import json
from pathlib import Path

import numpy as np

from beautystudio.model_store import digest
from scripts.summarize_photometric_pretraining import component_check


def summarize_run(directory):
    import torch  # Optional training dependency; not imported by the Photoshop service.
    history = json.loads((directory / 'history.json').read_text(encoding='utf-8'))
    audit = json.loads((directory / 'data-audit.json').read_text(encoding='utf-8'))
    if not history or [row['epoch'] for row in history] != list(range(1, len(history) + 1)):
        raise ValueError('Expected complete, contiguous training history.')
    for row in history:
        validation = row['validation']
        if (validation['split'] != 'validation' or validation['task'] != audit['task']
                or not all(np.isfinite(validation[key]) and validation[key] >= 0
                           for key in ('target_error_before', 'target_error_after'))):
            raise ValueError('Invalid validation history; test results cannot select an epoch.')
    best = min(history, key=lambda row: row['validation']['target_error_after'])
    checkpoint = directory / 'best.pt'
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if (saved['epoch'] + 1 != best['epoch'] or saved['data_audit']['fingerprint'] != audit['fingerprint']
            or saved['history'][-1] != best):
        raise ValueError('Best checkpoint does not match the recorded validation selection.')
    validation = best['validation']
    component = component_check({**validation, 'model_sha256': None})
    termination = None
    if (directory / 'termination.json').is_file():
        termination = json.loads((directory / 'termination.json').read_text(encoding='utf-8'))
        stopped = termination.get('epochs_completed')
        if (termination.get('status') != 'stopped-after-divergence' or type(stopped) is not int
                or not 1 <= stopped <= len(history)
                or type(termination.get('planned_epochs')) is not int
                or termination['planned_epochs'] < stopped):
            raise ValueError('Termination record disagrees with completed training history.')
        # If a run was subsequently resumed, retain the earlier failure but do
        # not present it as the state of the latest completed epoch.
        termination = {**termination, 'matches_last_completed_epoch': stopped == len(history)}
    return {'run': directory.name, 'architecture': saved['architecture'], 'settings': saved['settings'],
            'dataset_fingerprint': audit['fingerprint'], 'epochs_completed': len(history),
            'best_epoch': best['epoch'], 'checkpoint_sha256': digest(checkpoint),
            'selection': 'Lowest mean validation target error; ties select earliest epoch.',
            'validation_before': validation['target_error_before'],
            'validation_after': validation['target_error_after'],
            'beats_identity_baseline': validation['target_error_after'] < validation['target_error_before'],
            'validation_component': component, 'production_enabled': False,
            'termination_record': termination, 'test_evaluated_by_this_script': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or len({p.resolve() for p in args.runs}) != len(args.runs):
        raise ValueError('Use a new report path and distinct run directories.')
    rows = [summarize_run(path) for path in args.runs]
    result = {'protocol': 'photometric-pilots-v2', 'runs': rows,
              'validation_is_not_independent_test': True, 'professional_quality_evaluated': False,
              'production_enabled': False,
              'limitation': 'Synthetic targets on unretouched originals; failed pilots remain in the report.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'runs': len(rows), 'beats_baseline': sum(row['beats_identity_baseline'] for row in rows),
                      'component_passes': sum(row['validation_component']['synthetic_component_check'] == 'pass'
                                              for row in rows), 'test_used': False}))
