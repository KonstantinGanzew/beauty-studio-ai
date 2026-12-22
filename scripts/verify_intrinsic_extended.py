"""Reload extended-study checkpoints and audit RGB selection, sampling and saved pixels."""
import hashlib
import json

import numpy as np
import torch

from beautystudio.model_store import ROOT, digest
from training.data import local_path
from training.intrinsic_extended import OUTPUT, PLAN, PARENT_SHA, checked_plan, learning_rate, preferable, selection_metrics
from training.intrinsic_field_candidate import IntrinsicFieldCandidate
from training.intrinsic_field_net import IntrinsicFieldNet
from training.paired_data import read_pair
from training.train_intrinsic_fields import evaluate_pixels, state_digest, subject_batches


def load_rows(parent, rows):
    cache = ROOT/parent['cache']['directory']
    cache_report = json.loads((cache/'report.json').read_text(encoding='utf-8'))
    assert cache_report['completed'] and cache_report['plan_sha256'] == PARENT_SHA
    assert digest(cache/'completed.jsonl') == cache_report['journal_sha256']
    journal = {row['id']: row for row in (json.loads(line) for line in (cache/'completed.jsonl').read_text(encoding='utf-8').splitlines())}
    arrays, pixels, hashed = [], {}, {}
    for index, row in enumerate(rows):
        assert row['split'] in ('train', 'validation')
        path = cache/(row['id']+'.npy')
        assert digest(path) == journal[row['id']]['feature_sha256']
        assert journal[row['id']]['plan_sha256'] == PARENT_SHA
        for key, checksum in row['files_sha256'].items():
            name = row[key]
            if name not in hashed:
                hashed[name] = digest(local_path((ROOT/parent['manifest']).parent, name))
            assert hashed[name] == checksum
        arrays.append(np.load(path, allow_pickle=False))
        pixels[index] = read_pair((ROOT/parent['manifest']).parent, row)
    bank = torch.from_numpy(np.stack(arrays))
    assert bank.dtype == torch.float32 and bank.shape == (len(rows), 15, 96, 96)
    assert torch.isfinite(bank).all()
    return bank, pixels


def prediction(model, bank, variant, device):
    values = bank.clone()
    if variant == 'rgb-control':
        values[:, 3:12] = 0
    model.to(device)
    with torch.inference_mode():
        return np.concatenate([model(values[start:start+16].to(device)).cpu().numpy()
                               for start in range(0, len(values), 16)])


def verify():
    plan, parent = checked_plan()
    report_path = OUTPUT/'report.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    assert report['completed'] and report['plan_sha256'] == digest(PLAN)
    assert not report['network_attempts'] and not report['test_inference']
    assert report['identical_initial_weights'] and report['identical_sample_schedules']
    assert [item['variant'] for item in report['variants']] == plan['variants']
    assert report['cache_report_sha256'] == digest(ROOT/parent['cache']['directory']/'report.json')
    output = ROOT/'.artifacts/intrinsic-extended-verification-v1'
    output.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    rows = parent['samples']
    validation = [row for row in rows if row['split'] == 'validation']
    train_subjects = set(sorted({row['subject_id'] for row in rows if row['split'] == 'train'})[:16])
    training = [row for row in rows if row['split'] == 'train' and row['subject_id'] in train_subjects]
    assert len(validation) == 128 and len(training) == 80
    bank, pixels = load_rows(parent, validation)
    train_bank, train_pixels = load_rows(parent, training)
    groups, rng, schedule = subject_batches(rows), np.random.default_rng(plan['seed']), hashlib.sha256()
    seen = np.zeros(len(rows), np.int64)
    for _ in range(plan['steps']):
        batch = []
        for position in rng.integers(0, len(groups), plan['subjects_per_batch']):
            identity, corrections = groups[position]
            batch.extend((identity, corrections[int(rng.integers(len(corrections)))]))
        schedule.update(np.asarray(batch, np.int64).tobytes())
        np.add.at(seen, batch, 1)
    assert all(row['split'] == 'train' for index, row in enumerate(rows) if seen[index])
    comparisons = []
    for item in report['variants']:
        variant, run = item['variant'], OUTPUT/item['variant']
        for filename, key in (('best.pt', 'checkpoint_sha256'), ('field-best.pt', 'field_best_checkpoint_sha256'),
                              ('history.json', 'history_sha256'), ('validation-fields.npy', 'validation_fields_sha256'),
                              ('training-diagnostic-fields.npy', 'training_diagnostic_fields_sha256')):
            assert digest(run/filename) == item[key]
        assert item['steps_completed'] == plan['steps'] and item['validation_samples_used_by_optimizer'] == 0
        assert item['sample_schedule_sha256'] == schedule.hexdigest()
        assert item['training_pairs_seen'] == np.count_nonzero(seen)
        assert item['training_subjects_seen'] == len({row['subject_id'] for index, row in enumerate(rows) if seen[index]})
        torch.manual_seed(plan['seed'])
        model = IntrinsicFieldNet().eval()
        assert state_digest(model) == item['initial_state_sha256']
        history = json.loads((run/'history.json').read_text(encoding='utf-8'))
        assert [row['step'] for row in history] == list(range(0, plan['steps']+1, plan['evaluate_every']))
        chosen, selected_step = None, None
        for entry in history:
            assert entry['learning_rate'] == (learning_rate(entry['step'], plan) if entry['step'] else 0.)
            if preferable(entry['rgb_selection'], chosen):
                chosen, selected_step = entry['rgb_selection'], entry['step']
        assert selected_step == item['best_step']
        assert min(history, key=lambda row: row['validation_field_loss'])['step'] == item['field_best_step']
        payload = torch.load(run/'best.pt', map_location='cpu', weights_only=True)
        assert payload['architecture'] == 'intrinsic-field-decoder-v1'
        assert payload['step'] == selected_step and payload['plan_sha256'] == digest(PLAN) and payload['variant'] == variant
        model.load_state_dict(payload['state'], strict=True)
        cpu = prediction(model, bank, variant, 'cpu')
        saved = np.load(run/'validation-fields.npy', allow_pickle=False)
        assert np.allclose(cpu, saved, atol=1e-5, rtol=1e-5)
        np.save(output/(variant+'-cpu.npy'), cpu, allow_pickle=False)
        cuda_error = None
        if torch.cuda.is_available():
            gpu = prediction(model, bank, variant, 'cuda')
            np.save(output/(variant+'-cuda.npy'), gpu, allow_pickle=False)
            cuda_error = float(np.abs(gpu-saved).max())
            assert np.allclose(gpu, saved, atol=1e-5, rtol=1e-5)
        indices = list(range(len(validation)))
        metrics = evaluate_pixels(saved, indices, pixels, validation, plan['gates'], output/variant)
        assert metrics == item['metrics']
        assert selection_metrics(saved, indices, pixels, validation, plan['gates']) == chosen
        train_saved = np.load(run/'training-diagnostic-fields.npy', allow_pickle=False)
        train_cpu = prediction(model, train_bank, variant, 'cpu')
        assert np.allclose(train_cpu, train_saved, atol=1e-5, rtol=1e-5)
        assert item['training_diagnostic_ids'] == [row['id'] for row in training]
        assert evaluate_pixels(train_saved, list(range(len(training))), train_pixels, training, plan['gates'], output/(variant+'-train')) == item['training_diagnostic_metrics']
        candidate = IntrinsicFieldCandidate(OUTPUT, variant, 'cpu')
        candidate_field = candidate.predict(bank[0].numpy())
        assert candidate.selection_step == selected_step and np.allclose(candidate_field, cpu[0], atol=1e-5, rtol=1e-5)
        candidate.close()
        field_payload = torch.load(run/'field-best.pt', map_location='cpu', weights_only=True)
        assert field_payload['architecture'] == 'intrinsic-field-decoder-v1' and field_payload['variant'] == variant
        assert field_payload['step'] == item['field_best_step'] and field_payload['plan_sha256'] == digest(PLAN)
        model.load_state_dict(field_payload['state'], strict=True)
        field_prediction = prediction(model, bank, variant, 'cpu')
        field_metrics = evaluate_pixels(field_prediction, indices, pixels, validation, plan['gates'], output/(variant+'-field-best'))
        np.save(output/(variant+'-field-best-cpu.npy'), field_prediction, allow_pickle=False)
        comparisons.append({'variant': variant, 'selected_step': selected_step,
                            'selected_model_is_initial_zero': selected_step == 0,
                            'cpu_vs_saved_max_field_error': float(np.abs(cpu-saved).max()),
                            'cuda_vs_saved_max_field_error': cuda_error,
                            'validation_metrics_recomputed_exactly': True, 'training_diagnostic_metrics_recomputed_exactly': True,
                            'field_best_step': item['field_best_step'], 'field_best_cpu_metrics': field_metrics})
    result = {'protocol': plan['protocol'], 'plan_sha256': digest(PLAN), 'training_report_sha256': digest(report_path),
              'training': report, 'verification': comparisons, 'initial_weights_and_sampling_recomputed': True,
              'selection_recomputed_from_training_history': True, 'test_inference': False,
              'validation_is_reused_development_set': True, 'production_enabled': False,
              'professional_quality_verified': False, 'new_photoshop_processing_test': False,
              'code_sha256': {'scripts/verify_intrinsic_extended.py': digest(ROOT/'scripts/verify_intrinsic_extended.py')}}
    destination = ROOT/'docs/results/intrinsic-extended-v1.json'
    with destination.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({'summary_sha256': digest(destination), 'variants': [
        {'variant': item['variant'], 'selected_step': item['best_step'], 'passed': item['metrics']['passed']}
        for item in report['variants']]}), flush=True)


if __name__ == '__main__':
    verify()
