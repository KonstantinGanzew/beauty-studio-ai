import json

import pytest

torch = pytest.importorskip('torch', reason='Optional training summary')
pytestmark = pytest.mark.training


def make_run(path):
    validation = {'task': 'skin_tone', 'split': 'validation', 'target_error_before': .1,
                  'target_error_after': .2, 'correction_target_error_before': .1,
                  'correction_target_error_after': .2, 'mean_identity_rgb_change': 0.,
                  'worst_identity_mean_rgb_change': 0., 'outside_max_rgb_error': 0, 'protected_max_rgb_error': 0,
                  'per_image': [{'pair_kind': 'correction'}] * 16 + [{'pair_kind': 'identity'}] * 8}
    history = [{'epoch': 1, 'validation': validation},
               {'epoch': 2, 'validation': {**validation, 'target_error_after': .3}}]
    audit = {'task': 'skin_tone', 'fingerprint': 'test-only-fingerprint'}
    saved = {'epoch': 0, 'data_audit': audit, 'history': history[:1],
             'architecture': 'retouch-field-pyramid-v3', 'settings': {}}
    (path / 'history.json').write_text(json.dumps(history), encoding='utf-8')
    (path / 'data-audit.json').write_text(json.dumps(audit), encoding='utf-8')
    torch.save(saved, path / 'best.pt')
    return history, saved


def test_best_trained_epoch_can_still_fail_identity_baseline_and_quality(tmp_path):
    from scripts.summarize_photometric_pilots import summarize_run
    make_run(tmp_path)
    summary = summarize_run(tmp_path)
    assert summary['best_epoch'] == 1 and summary['epochs_completed'] == 2
    assert not summary['beats_identity_baseline'] and not summary['production_enabled']
    assert summary['validation_component']['synthetic_component_check'] == 'fail'
    assert not summary['test_evaluated_by_this_script']


def test_summary_retains_divergence_and_distinguishes_a_resumed_history(tmp_path):
    from scripts.summarize_photometric_pilots import summarize_run
    make_run(tmp_path)
    path = tmp_path / 'termination.json'
    record = {'status': 'stopped-after-divergence', 'planned_epochs': 16, 'epochs_completed': 2}
    path.write_text(json.dumps(record))
    summary = summarize_run(tmp_path)
    assert summary['termination_record']['planned_epochs'] == 16
    assert summary['termination_record']['matches_last_completed_epoch']
    record['epochs_completed'] = 1
    path.write_text(json.dumps(record))
    assert not summarize_run(tmp_path)['termination_record']['matches_last_completed_epoch']


def test_summary_rejects_a_stop_epoch_beyond_the_saved_history(tmp_path):
    from scripts.summarize_photometric_pilots import summarize_run
    make_run(tmp_path)
    (tmp_path / 'termination.json').write_text(json.dumps(
        {'status': 'stopped-after-divergence', 'planned_epochs': 16, 'epochs_completed': 3}))
    with pytest.raises(ValueError, match='Termination'):
        summarize_run(tmp_path)


@pytest.mark.parametrize('corruption', ['test_split', 'checkpoint_epoch', 'nonfinite', 'missing_epoch'])
def test_summary_rejects_test_selection_and_inconsistent_history(tmp_path, corruption):
    from scripts.summarize_photometric_pilots import summarize_run
    history, saved = make_run(tmp_path)
    if corruption == 'test_split':
        history[0]['validation']['split'] = 'test'
    elif corruption == 'checkpoint_epoch':
        saved['epoch'] = 1
    elif corruption == 'nonfinite':
        history[1]['validation']['target_error_after'] = float('nan')
    else:
        history[1]['epoch'] = 3
    (tmp_path / 'history.json').write_text(json.dumps(history), encoding='utf-8')
    torch.save(saved, tmp_path / 'best.pt')
    with pytest.raises(ValueError):
        summarize_run(tmp_path)
