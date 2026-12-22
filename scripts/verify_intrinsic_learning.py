"""Reload selected decoders, compare CUDA/CPU and verify validation metrics from saved pixels."""
import json

import numpy as np
import torch

from beautystudio.imaging import load_rgb
from beautystudio.model_store import ROOT, digest
from beautystudio.photometric import render_rgb
from training.intrinsic_features import dense_field
from training.intrinsic_field_net import IntrinsicFieldNet
from training.intrinsic_field_candidate import IntrinsicFieldCandidate
from training.paired_data import read_pair
from training.train_intrinsic_fields import evaluate_pixels


def verify():
    plan_path = ROOT/'data/examples/intrinsic-field-plan-v1.json'
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    directory = ROOT/'runs/intrinsic-field-learning-v1'
    report_path = directory/'report.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    if not report['completed'] or report['plan_sha256'] != digest(plan_path):
        raise ValueError('Training incomplete or plan changed.')
    for path, checksum in report['code_sha256'].items():
        if digest(ROOT/path) != checksum:
            raise ValueError('Executed training source changed.')
    output = ROOT/'.artifacts/intrinsic-field-verification-v1'
    output.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    rows = plan['samples']
    indices = [index for index, row in enumerate(rows) if row['split'] == 'validation']
    assert len(indices) == 128 and len({rows[index]['subject_id'] for index in indices}) == 32
    cache = ROOT/plan['cache']['directory']
    journal = {row['id']: row for row in (json.loads(line) for line in (cache/'completed.jsonl').read_text(encoding='utf-8').splitlines())}
    arrays, pixels = [], {}
    for index in indices:
        row = rows[index]
        path = cache/(row['id']+'.npy')
        assert digest(path) == journal[row['id']]['feature_sha256']
        arrays.append(np.load(path, allow_pickle=False))
        pixels[index] = read_pair((ROOT/plan['manifest']).parent, row)
    inputs = torch.from_numpy(np.stack(arrays))
    comparisons = []
    for item in report['variants']:
        name = item['variant']
        run = directory/name
        assert digest(run/'best.pt') == item['checkpoint_sha256']
        assert digest(run/'history.json') == item['history_sha256']
        assert digest(run/'validation-fields.npy') == item['validation_fields_sha256']
        payload = torch.load(run/'best.pt', map_location='cpu', weights_only=True)
        assert payload['architecture'] == 'intrinsic-field-decoder-v1' and payload['variant'] == name
        assert payload['plan_sha256'] == digest(plan_path) and payload['step'] == item['best_step']
        history = json.loads((run/'history.json').read_text(encoding='utf-8'))
        expected = min(history, key=lambda row: row['validation_field_loss'])
        assert expected['step'] == item['best_step'] and history[-1]['step'] == plan['training']['steps']
        model = IntrinsicFieldNet().eval()
        model.load_state_dict(payload['state'], strict=True)
        adapted = inputs.clone()
        if name == 'rgb-control':
            adapted[:, 3:12] = 0
        devices = ['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']
        predictions = {}
        with torch.inference_mode():
            for device in devices:
                model.to(device)
                predictions[device] = np.concatenate([model(adapted[start:start+16].to(device)).cpu().numpy()
                                                     for start in range(0, len(indices), 16)])
                np.save(output/(name+'-'+device+'.npy'), predictions[device], allow_pickle=False)
        saved = np.load(run/'validation-fields.npy', allow_pickle=False)
        reload_device = report['device'] if report['device'] in predictions else 'cpu'
        actual = predictions[reload_device]
        error = np.abs(actual-saved)
        assert np.isfinite(actual).all()
        if reload_device == report['device']:
            assert np.allclose(actual, saved, atol=1e-5, rtol=1e-5)
        checked = evaluate_pixels(saved, indices, pixels, rows, plan['gates'], output/(name+'-reconstructed'))
        assert checked == item['metrics']
        cpu_pixel_max = 0
        for position, index in enumerate(indices):
            source, _, editable, protected = pixels[index]
            original, _ = load_rgb(run/'validation'/(rows[index]['id']+'.png'))
            reconstructed, _ = load_rgb(output/(name+'-reconstructed')/(rows[index]['id']+'.png'))
            assert np.array_equal(original, reconstructed)
            cpu = render_rgb(source, dense_field(predictions['cpu'][position], source.shape[:2]), 'dodge_burn', editable, protected)
            cpu_pixel_max = max(cpu_pixel_max, int(np.abs(cpu.astype(np.int16)-original.astype(np.int16)).max()))
            assert np.array_equal(cpu[~editable | protected], source[~editable | protected])
        difference = np.abs(predictions['cpu']-saved)
        position = next(i for i, index in enumerate(indices) if rows[index]['pair_kind'] == 'correction')
        example = inputs[position].numpy()
        candidate = IntrinsicFieldCandidate(directory, name, 'auto')
        before_recovery = candidate.predict(example)
        initial_device = candidate.device
        normal_forward = candidate._forward
        injected = []

        def controlled(value):
            if candidate.device == 'cuda':
                injected.append(True)
                raise RuntimeError('Controlled decoder CUDA forward failure.')
            return normal_forward(value)

        candidate._forward = controlled
        recovered = candidate.predict(example)
        repeated = candidate.predict(example)
        fresh = IntrinsicFieldCandidate(directory, name, 'cpu')
        fresh_result = fresh.predict(example)
        assert candidate.device == 'cpu' and np.array_equal(recovered, repeated) and np.array_equal(recovered, fresh_result)
        recovery = {'initial_device': initial_device, 'controlled_cuda_failures': len(injected),
                    'fallback': candidate.fallback, 'cpu_repeat_and_fresh_exact': True,
                    'initial_vs_recovered_field_max_error': float(np.abs(before_recovery-recovered).max())}
        candidate.close()
        fresh.close()
        comparisons.append({'variant': name, 'selected_step': item['best_step'],
                            'training_device': report['device'], 'reload_device': reload_device,
                            'same_device_reload_field_max_error': float(error.max()) if reload_device == report['device'] else None,
                            'cpu_vs_training_device_field_max_error': float(difference.max()),
                            'cpu_vs_training_device_field_mean_error': float(difference.mean()),
                            'cpu_vs_saved_rgb8_max_error': cpu_pixel_max,
                            'selected_candidate_recovery': recovery,
                            'metrics_recomputed_exactly': True, 'devices': devices,
                            'gate_passed': checked['passed'], 'validation_rows': len(indices)})
    result = {'protocol': plan['protocol'], 'training_report_sha256': digest(report_path),
              'plan_sha256': digest(plan_path), 'comparisons': comparisons,
              'same_initial_weights': report['identical_initial_weights'],
              'same_training_sample_schedule': report['identical_sample_schedules'],
              'test_inference': False, 'production_enabled': False,
              'code_sha256': {path: digest(ROOT/path) for path in (
                  'scripts/verify_intrinsic_learning.py', 'training/intrinsic_field_candidate.py')}}
    (output/'report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    verify()
