import json

import pytest

torch = pytest.importorskip('torch', reason='Optional experiment audit')
pytestmark = pytest.mark.training


def fixture_run(path):
    validation = {'task': 'skin_tone', 'split': 'validation', 'target_error_before': .1,
                  'target_error_after': .2, 'correction_target_error_before': .1,
                  'correction_target_error_after': .2, 'mean_identity_rgb_change': 0.,
                  'worst_identity_mean_rgb_change': 0., 'outside_max_rgb_error': 0, 'protected_max_rgb_error': 0,
                  'per_image': [{'pair_kind': 'correction'}] * 16 + [{'pair_kind': 'identity'}] * 8}
    history = [{'epoch': 1, 'validation': validation},
               {'epoch': 2, 'validation': {**validation, 'target_error_after': .3}}]
    audit = {'task': 'skin_tone', 'fingerprint': 'fixture-only'}
    settings = {'loss': 'direct-photometric-field-v1'}
    saved = {'epoch': 0, 'history': history[:1], 'data_audit': audit,
             'architecture': 'retouch-field-local-contrast-v4', 'settings': settings}
    (path / 'history.json').write_text(json.dumps(history))
    (path / 'data-audit.json').write_text(json.dumps(audit))
    torch.save(saved, path / 'best.pt')
    torch.save({**saved, 'epoch': 1, 'history': history}, path / 'last.pt')
    return {'epochs': 2, 'settings': settings, 'dataset_fingerprint': 'fixture-only'}, saved['architecture']


def test_completed_failed_experiment_is_recorded_without_approving_deployment(tmp_path):
    from scripts.summarize_photometric_direct import completed_run
    plan, architecture = fixture_run(tmp_path)
    report = completed_run(tmp_path, plan, architecture)
    assert report['epochs_completed'] == 2
    assert report['validation_component']['synthetic_component_check'] == 'fail'
    assert not report['production_enabled'] and not report['test_evaluated_by_this_script']


@pytest.mark.parametrize('corruption', ['unfinished', 'settings', 'last_checkpoint'])
def test_frozen_experiment_rejects_incomplete_or_inconsistent_results(tmp_path, corruption):
    from scripts.summarize_photometric_direct import completed_run
    plan, architecture = fixture_run(tmp_path)
    if corruption == 'unfinished':
        plan['epochs'] = 16
    elif corruption == 'settings':
        plan['settings'] = {'loss': 'other-loss'}
    else:
        saved = torch.load(tmp_path / 'last.pt', weights_only=True)
        saved['history'][-1]['validation']['target_error_after'] = .01
        torch.save(saved, tmp_path / 'last.pt')
    with pytest.raises(ValueError):
        completed_run(tmp_path, plan, architecture)
