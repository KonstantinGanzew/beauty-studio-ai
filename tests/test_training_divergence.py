import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch', reason='Optional paired training')
pytestmark = pytest.mark.training


def test_divergence_guard_has_two_epoch_grace_and_never_approves_a_model():
    from training.paired import validation_diverged
    score = {'target_error_before': .01, 'target_error_after': .5}
    assert not validation_diverged(score, 2, 10)
    assert validation_diverged(score, 3, 10)
    assert not validation_diverged(score, 20, None)
    assert not validation_diverged({'target_error_before': .01, 'target_error_after': .1}, 3, 10)
    assert validation_diverged({'target_error_before': 0, 'target_error_after': .01}, 3, 10)


@pytest.mark.parametrize('ratio', [0, 1, float('nan'), float('inf')])
def test_invalid_divergence_ratio_is_rejected_before_dataset_access(ratio):
    from training.paired import train
    with pytest.raises(ValueError, match='ratio'):
        train(SimpleNamespace(max_validation_ratio=ratio))


def test_validation_divergence_stops_at_boundary_and_preserves_best_and_last(tmp_path, monkeypatch):
    import training.paired as paired
    from training.paired_smoke import create_pairs
    manifest = create_pairs(tmp_path / 'data', 'skin_tone')
    args = SimpleNamespace(manifest=manifest, output=tmp_path / 'run', device='cpu', epochs=6,
                           steps=1, batch_size=2, tile=64, threads=2, seed=42, lr=.001,
                           smoothness=.001, limit=.2, resume=None, local_contrast=True,
                           loss='field', cache_mib=1, max_validation_ratio=10)
    scores = iter([.01, .02, .5])
    monkeypatch.setattr(paired, 'evaluate_fields', lambda *a, **k:
                        {'target_error_before': .01, 'target_error_after': next(scores)})
    with pytest.raises(RuntimeError, match='divergence'):
        paired.train(args)
    history = json.loads((args.output / 'history.json').read_text())
    assert len(history) == 3
    best = torch.load(args.output / 'best.pt', map_location='cpu', weights_only=True)
    last = torch.load(args.output / 'last.pt', map_location='cpu', weights_only=True)
    assert best['epoch'] == 0 and last['epoch'] == 2
    assert last['settings']['max_validation_error_ratio'] == 10
    status = json.loads((args.output / 'termination.json').read_text())
    assert status['status'] == 'stopped-after-divergence' and status['epochs_completed'] == 3
    assert status['planned_epochs'] == 6 and not status['test_inference_used']
    args.resume, args.max_validation_ratio = args.output / 'last.pt', 20
    with pytest.raises(ValueError, match='identical'):
        paired.train(args)
