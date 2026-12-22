import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from beautystudio.model_store import digest
from beautystudio.photometric import render_rgb
from training.intrinsic_features import dense_field, features, rgb_control, supervision


def arrays():
    rng = np.random.default_rng(42)
    source = rng.integers(12000, 38000, (128, 128, 3), dtype=np.uint16)
    components = rng.uniform(.1, .7, (3, 128, 128, 3)).astype(np.float32)
    editable = np.ones((128, 128), bool)
    editable[:8] = False
    return source, components, editable


def test_intrinsic_features_keep_input_precision_and_normalize_shading_scale():
    source, components, editable = arrays()
    first = features(source, components, editable)
    scaled = components.copy()
    scaled[1] *= .5
    second = features(source, scaled, editable)
    assert first.shape == (15, 96, 96) and first.dtype == np.float32
    assert np.allclose(first, second, atol=1e-6)
    quantized = (np.round(source/257)*257).astype(np.uint16)
    assert not np.array_equal(first[:3], features(quantized, components, editable)[:3])
    control = rgb_control(first[None])
    assert not control[:, 3:12].any()
    assert np.array_equal(control[:, :3], first[None, :3])
    assert np.array_equal(control[:, 12:], first[None, 12:])
    components[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        features(source, components, editable)


def test_intrinsic_supervision_recovers_known_ev_and_protected_mask():
    source, _, editable = arrays()
    protected = np.zeros_like(editable)
    protected[35:60, 35:60] = True
    editable &= ~protected
    target = render_rgb(source, np.full((128, 128, 1), .2, np.float32), 'dodge_burn', editable, protected)
    coarse, counts, valid = supervision(source, target, editable, protected)
    assert np.max(np.abs(coarse[counts > .99]-.2)) < .001
    assert not valid[protected].any()
    identity, _, _ = supervision(source, source, editable, protected)
    assert not identity.any()
    result = render_rgb(source, dense_field(coarse, source.shape[:2]), 'dodge_burn', editable, protected)
    assert np.array_equal(result[~editable], source[~editable])
    with pytest.raises(ValueError):
        supervision(source, target, editable | protected, protected)


def test_intrinsic_decoder_learns_nonzero_bounded_field_and_preserves_input():
    torch = pytest.importorskip('torch')
    from training.intrinsic_field_net import IntrinsicFieldNet, field_loss
    old_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        with torch.random.fork_rng():
            torch.manual_seed(42)
            model = IntrinsicFieldNet()
            inputs = torch.rand(2, 15, 96, 96)
            saved = inputs.clone()
            target = torch.full((2, 1, 96, 96), .2)
            target[:, :, :48] = 0
            weights = torch.ones_like(target)
            assert not model(inputs).any()
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
            initial = field_loss(model(inputs), target, weights).item()
            for _ in range(20):
                optimizer.zero_grad()
                loss = field_loss(model(inputs), target, weights)
                loss.backward()
                optimizer.step()
            prediction = model(inputs)
            assert field_loss(prediction, target, weights).item() < initial*.8
            assert prediction.abs().max().item() <= .8 and prediction.abs().max().item() > .01
            assert torch.equal(inputs, saved)
    finally:
        torch.set_num_threads(old_threads)


def cache_fixture(tmp_path, monkeypatch):
    import scripts.cache_intrinsic_fields as module
    directory = tmp_path / 'data/examples'
    directory.mkdir(parents=True)
    manifest = tmp_path / 'manifest.json'
    manifest.write_text('{}')
    Image.fromarray(np.full((128, 128), 255, np.uint8)).save(tmp_path/'mask.png')
    Image.fromarray(np.zeros((128, 128), np.uint8)).save(tmp_path/'protected.png')
    rows = []
    for index in range(2):
        name = f'input-{index}.png'
        Image.fromarray(np.full((128, 128, 3), 100+index, np.uint8)).save(tmp_path/name)
        row = {'id': str(index), 'image': name, 'target': 'MISSING-TARGET.png',
               'editable_mask': 'mask.png', 'protected_mask': 'protected.png'}
        row['files_sha256'] = {key: digest(tmp_path/row[key]) for key in ('image', 'editable_mask', 'protected_mask')}
        rows.append(row)
    plan = {'protocol': 'unit-test', 'manifest': 'manifest.json', 'manifest_sha256': digest(manifest),
            'code_sha256': {}, 'samples': rows, 'cache': {'directory': 'cache', 'device': 'cpu', 'precision': 'auto',
                                                       'seeds': [42, 43, 44], 'steps': 4, 'analysis_resolution': 384}}
    (directory/'intrinsic-field-plan-v1.json').write_text(json.dumps(plan))
    calls = []

    class Model:
        def __init__(self, *args):
            self.device, self.fallback = 'cpu', None
            self.pipeline = SimpleNamespace(unet=SimpleNamespace(dtype='test-float32'))

        def predict(self, source, **kwargs):
            calls.append(kwargs['seed'])
            self.last_noise = {'seed': kwargs['seed']}
            return np.repeat((source.astype(np.float32)/255)[None], 3, axis=0)

        def close(self):
            pass

    monkeypatch.setattr(module, 'ROOT', tmp_path)
    monkeypatch.setattr(module, 'MarigoldStable', Model)
    return module, calls


def test_intrinsic_cache_resumes_without_target_access_or_duplicate_inference(tmp_path, monkeypatch):
    module, calls = cache_fixture(tmp_path, monkeypatch)
    module.cache(max_new=1)
    checksum = digest(tmp_path/'cache/0.npy')
    module.cache()
    module.cache()
    report = json.loads((tmp_path/'cache/report.json').read_text())
    assert calls == [42, 43, 44]*2
    assert report['completed'] and report['successful_marigold_calls'] == 6
    assert digest(tmp_path/'cache/0.npy') == checksum
    assert not report['target_opened']


def test_intrinsic_cache_rejects_modified_completed_features(tmp_path, monkeypatch):
    module, calls = cache_fixture(tmp_path, monkeypatch)
    module.cache(max_new=1)
    (tmp_path/'cache/0.npy').write_bytes(b'changed')
    with pytest.raises(ValueError, match='cache changed'):
        module.cache()
    assert len(calls) == 3


def test_intrinsic_training_batches_exclude_validation_and_require_identity():
    pytest.importorskip('torch')
    from training.train_intrinsic_fields import subject_batches
    rows = [{'subject_id': 'train-person', 'split': 'train', 'pair_kind': 'identity'},
            {'subject_id': 'train-person', 'split': 'train', 'pair_kind': 'correction'},
            {'subject_id': 'validation-person', 'split': 'validation', 'pair_kind': 'identity'},
            {'subject_id': 'test-person', 'split': 'test', 'pair_kind': 'correction'}]
    assert subject_batches(rows) == [(0, [1])]
    with pytest.raises(ValueError, match='one identity'):
        subject_batches(rows[1:])


def test_intrinsic_validation_renders_predictions_without_target_support(tmp_path):
    pytest.importorskip('torch')
    from training.train_intrinsic_fields import evaluate_pixels
    source, _, editable = arrays()
    source = (source//257).astype(np.uint8)
    protected = np.zeros_like(editable)
    protected[35:60, 35:60] = True
    editable &= ~protected
    fields = np.full((1, 96, 96), .2, np.float32)
    target = render_rgb(source, dense_field(fields, source.shape[:2]), 'dodge_burn', editable, protected)
    pixels = {0: (source, target, editable, protected), 1: (source, source, editable, protected)}
    rows = [{'id': 'correction', 'subject_id': 'person-a', 'pair_kind': 'correction'},
            {'id': 'identity', 'subject_id': 'person-b', 'pair_kind': 'identity'}]
    limits = {'mean_correction_error_improvement_min': .1, 'mean_identity_rgb8_change_max': .5,
              'worst_identity_mean_rgb8_change_max': 1.}
    predictions = np.stack((fields, fields*0))
    result = evaluate_pixels(predictions, [0, 1], pixels, rows, limits, tmp_path/'oracle-fields')
    assert result['passed'] and result['correction_error_improvement'] == 1
    bad = evaluate_pixels(predictions*0, [0, 1], pixels, rows, limits, tmp_path/'identity-only')
    assert not bad['passed'] and not bad['gates']['correction']


def test_intrinsic_training_selects_reloadable_checkpoints_with_identical_ablation_schedule(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    import training.train_intrinsic_fields as module
    from training.intrinsic_field_net import IntrinsicFieldNet
    source, components, editable = arrays()
    source = (source//257).astype(np.uint8)
    protected = np.zeros_like(editable)
    target = render_rgb(source, np.full((128, 128, 1), .2, np.float32), 'dodge_burn', editable, protected)
    feature = features(source, components, editable)
    desired, weights, _ = supervision(source, target, editable, protected)
    rows = [{'id': str(index), 'subject_id': 'train' if index < 2 else 'validation',
             'split': 'train' if index < 2 else 'validation',
             'pair_kind': 'identity' if index % 2 == 0 else 'correction'} for index in range(4)]
    inputs = torch.from_numpy(np.stack([feature]*4))
    targets = torch.from_numpy(np.stack([desired*0, desired, desired*0, desired]))
    counts = torch.from_numpy(np.stack([weights]*4))
    pixels = {2: (source, source, editable, protected), 3: (source, target, editable, protected)}
    plan = {'protocol': 'unit-training-loop', 'code_sha256': {}, 'samples': rows,
            'training': {'variants': ['rgb-control', 'rgb-intrinsic'], 'steps': 2, 'evaluate_every': 1,
                         'seed': 42, 'learning_rate': .001, 'weight_decay': .0001, 'subjects_per_batch': 4},
            'gates': {'mean_correction_error_improvement_min': .1, 'mean_identity_rgb8_change_max': .5,
                      'worst_identity_mean_rgb8_change_max': 1.}}
    (tmp_path/'data/examples').mkdir(parents=True)
    (tmp_path/'runs').mkdir()
    (tmp_path/'data/examples/intrinsic-field-plan-v1.json').write_text(json.dumps(plan))
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    monkeypatch.setattr(module, 'load_bank', lambda *args: (inputs, targets, counts, pixels, 'unit-cache'))
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    old_threads = torch.get_num_threads()
    old_flags = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark)
    try:
        module.train()
        directory = tmp_path/'runs/intrinsic-field-learning-v1'
        report = json.loads((directory/'report.json').read_text())
        assert report['completed'] and report['identical_initial_weights'] and report['identical_sample_schedules']
        assert all(item['validation_samples_used_by_optimizer'] == 0 for item in report['variants'])
        for item in report['variants']:
            output = directory/item['variant']
            checkpoint = torch.load(output/'best.pt', map_location='cpu', weights_only=True)
            model = IntrinsicFieldNet().eval()
            model.load_state_dict(checkpoint['state'], strict=True)
            with torch.inference_mode():
                actual = model(module.variant_inputs(inputs, [2, 3], item['variant'])).numpy()
            assert np.array_equal(actual, np.load(output/'validation-fields.npy', allow_pickle=False))
    finally:
        torch.set_num_threads(old_threads)
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark = old_flags
