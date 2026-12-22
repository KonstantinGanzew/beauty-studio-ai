import json

import numpy as np
import pytest

from beautystudio.model_store import ROOT, digest


def checkpoint_fixture(tmp_path):
    torch = pytest.importorskip('torch')
    from training.intrinsic_field_net import IntrinsicFieldNet
    model = IntrinsicFieldNet()
    with torch.no_grad():
        model.head.weight[:, 19] = .05  # Direct, nonzero response to an intrinsic feature.
    report = {'completed': True, 'plan_sha256': '0'*64, 'variants': [],
              'code_sha256': {path: digest(ROOT/path) for path in (
                  'training/intrinsic_features.py', 'training/intrinsic_field_net.py')}}
    for variant in ('rgb-control', 'rgb-intrinsic'):
        path = tmp_path/variant
        path.mkdir()
        checkpoint = path/'best.pt'
        torch.save({'architecture': 'intrinsic-field-decoder-v1', 'variant': variant,
                    'plan_sha256': report['plan_sha256'], 'step': 7, 'state': model.state_dict()}, checkpoint)
        report['variants'].append({'variant': variant, 'checkpoint_sha256': digest(checkpoint),
                                   'best_step': 7, 'metrics': {'passed': False}})
    (tmp_path/'report.json').write_text(json.dumps(report), encoding='utf-8')


def test_selected_decoder_preserves_ablation_and_rejects_changed_checkpoint(tmp_path):
    checkpoint_fixture(tmp_path)
    from training.intrinsic_field_candidate import IntrinsicFieldCandidate
    inputs = np.random.default_rng(42).uniform(-1, 1, (15, 96, 96)).astype(np.float32)
    original = inputs.copy()
    intrinsic = IntrinsicFieldCandidate(tmp_path, device='cpu')
    control = IntrinsicFieldCandidate(tmp_path, 'rgb-control', 'cpu')
    assert np.abs(intrinsic.predict(inputs)).max() > .01
    assert not control.predict(inputs).any()
    assert np.array_equal(inputs, original) and not intrinsic.validation_passed
    intrinsic.close()
    control.close()
    with (tmp_path/'rgb-intrinsic/best.pt').open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError, match='checkpoint changed'):
        IntrinsicFieldCandidate(tmp_path, device='cpu')


def test_selected_decoder_reloads_cpu_after_controlled_cuda_forward_failure(tmp_path, monkeypatch):
    checkpoint_fixture(tmp_path)
    from training.intrinsic_field_candidate import IntrinsicFieldCandidate
    candidate = IntrinsicFieldCandidate(tmp_path, device='cpu')
    inputs = np.random.default_rng(43).uniform(-1, 1, (15, 96, 96)).astype(np.float32)
    expected = candidate.predict(inputs)
    original_model = candidate.model
    original_forward = candidate._forward
    candidate.device = 'cuda'

    def controlled(value):
        if candidate.device == 'cuda':
            raise RuntimeError('Controlled CUDA failure for the CPU recovery contract.')
        return original_forward(value)

    monkeypatch.setattr(candidate, '_forward', controlled)
    result = candidate.predict(inputs)
    assert candidate.device == 'cpu' and candidate.model is not original_model
    assert candidate.fallback == 'CUDA execution failed: RuntimeError'
    assert np.array_equal(result, expected)
    candidate.close()


def test_selected_decoder_rejects_invalid_features_and_closed_use(tmp_path):
    checkpoint_fixture(tmp_path)
    from training.intrinsic_field_candidate import IntrinsicFieldCandidate
    candidate = IntrinsicFieldCandidate(tmp_path, device='cpu')
    good = np.zeros((15, 96, 96), np.float32)
    for bad in (good[:, :64], good.astype(np.float16), good+np.nan, good+2):
        with pytest.raises(ValueError, match='features'):
            candidate.predict(bad)
    assert candidate.fallback is None
    candidate.close()
    with pytest.raises(RuntimeError, match='closed'):
        candidate.predict(good)


def test_native_learned_preview_keeps_rgb16_profile_masks_and_single_strength(tmp_path, monkeypatch):
    pytest.importorskip('torch')
    from types import SimpleNamespace
    from PIL import ImageCms
    import scripts.review_learned_dodge as module
    from beautystudio.imaging import composite, load_mask, load_rgb, save_rgb
    source = np.random.default_rng(42).integers(10000, 45000, (256, 256, 3), dtype=np.uint16)
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    path = tmp_path/'source.png'
    save_rgb(path, source, profile)
    checksum = digest(path)
    protected = np.zeros((256, 256), np.uint8)
    protected[85:110, 100:155] = 255

    class Faces:
        def landmarks3d(self, image):
            points = np.full((478, 3), .5, np.float32)
            points[:, 2] = 0
            points[0, :2], points[1, :2] = [.2, .2], [.8, .8]
            points[234, :2], points[454, :2] = [.3, .5], [.7, .5]
            return [points]

        def close(self):
            pass

    class Skin:
        def predict(self, image, mode):
            mask = np.ones(image.shape[:2], np.float32)
            mask[:6] = 0
            return mask

        def close(self):
            pass

    class Decoder:
        device, fallback = 'cpu', None
        checkpoint_sha256, plan_sha256, training_report_sha256 = 'unit-checkpoint', 'unit-plan', 'unit-report'
        selection_step, validation_passed = 1, False

        def __init__(self, *args):
            pass

        def predict(self, inputs):
            assert inputs.dtype == np.float32 and inputs.shape == (15, 96, 96)
            return np.full((1, 96, 96), .12, np.float32)

        def close(self):
            pass

    monkeypatch.setattr(module, 'FaceEngine', Faces)
    monkeypatch.setattr(module, 'SkinEngine', Skin)
    monkeypatch.setattr(module, 'IntrinsicFieldCandidate', Decoder)
    monkeypatch.setattr(module, 'rasterize_features', lambda *args: SimpleNamespace(mask=protected))
    output = tmp_path/'preview'
    module.review(path, output, variant='rgb-control', device='cpu', strength=.5)
    effect, effect_profile = load_rgb(output/'effect.png')
    result, result_profile = load_rgb(output/'result.png')
    mask = load_mask(output/'mask.png', source.shape[:2])
    assert profile == effect_profile == result_profile and result.dtype == np.uint16
    assert np.array_equal(result, composite(source, effect, mask, .5))
    assert np.array_equal(result[(mask == 0) | (protected > 0)], source[(mask == 0) | (protected > 0)])
    changed = np.any(result != source, axis=-1)
    assert changed.any() and np.any(result[changed] % 257 != 0)
    assert digest(path) == checksum
    report = json.loads((output/'report.json').read_text())
    assert not report['intrinsic']['used'] and not report['network_attempts']
