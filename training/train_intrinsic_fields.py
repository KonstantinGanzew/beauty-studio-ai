"""Train a paired RGB/intrinsic exposure ablation with subject-disjoint validation."""
import json
import hashlib
from pathlib import Path
import socket
import time

import numpy as np
import torch

from beautystudio.imaging import save_rgb
from beautystudio.model_store import ROOT, digest
from beautystudio.photometric import render_rgb
from .data import local_path
from .paired_data import read_pair
from .intrinsic_features import CHANNELS, GRID, dense_field, supervision
from .intrinsic_field_net import IntrinsicFieldNet, field_loss


def state_digest(model):
    hasher = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        hasher.update(key.encode())
        hasher.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return hasher.hexdigest()


def variant_inputs(bank, indices, variant):
    result = bank[indices].clone()
    if variant == 'rgb-control':
        result[:, 3:12] = 0
    elif variant != 'rgb-intrinsic':
        raise ValueError('Unknown ablation variant.')
    return result


def load_bank(plan, plan_sha, device):
    manifest = ROOT / plan['manifest']
    if digest(manifest) != plan['manifest_sha256']:
        raise ValueError('Paired source manifest changed.')
    cache = ROOT / plan['cache']['directory']
    report_path = cache/'report.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    journal_path = cache/'completed.jsonl'
    if (not report['completed'] or report['plan_sha256'] != plan_sha
            or report['journal_sha256'] != digest(journal_path)):
        raise ValueError('Feature extraction is incomplete or changed.')
    journal = [json.loads(line) for line in journal_path.read_text(encoding='utf-8').splitlines()]
    entries = {item['id']: item for item in journal}
    rows = plan['samples']
    if len(journal) != len(entries) or set(entries) != {row['id'] for row in rows}:
        raise ValueError('Feature journal membership mismatch.')
    if any(row['split'] not in ('train', 'validation') for row in rows):
        raise ValueError('Test samples cannot enter this training or validation run.')
    subjects = {split: {row['subject_id'] for row in rows if row['split'] == split} for split in ('train', 'validation')}
    if subjects['train'] & subjects['validation']:
        raise ValueError('Subject leakage between training and validation.')
    inputs = np.empty((len(rows), CHANNELS, GRID, GRID), np.float32)
    targets = np.empty((len(rows), 1, GRID, GRID), np.float32)
    weights = np.empty_like(targets)
    hashed, validation_pixels = {}, {}
    for index, row in enumerate(rows):
        entry = entries[row['id']]
        path = cache/(row['id']+'.npy')
        if (entry['plan_sha256'] != plan_sha or entry['source_sha256'] != row['files_sha256']['image']
                or entry['target_opened'] or entry['network_attempts'] or digest(path) != entry['feature_sha256']):
            raise ValueError('Cached feature provenance mismatch.')
        array = np.load(path, allow_pickle=False)
        if array.dtype != np.float32 or array.shape != inputs.shape[1:] or not np.isfinite(array).all():
            raise ValueError('Invalid cached feature tensor.')
        inputs[index] = array
        for key, checksum in row['files_sha256'].items():
            filename = row[key]
            if filename not in hashed:
                hashed[filename] = digest(local_path(manifest.parent, filename))
            if hashed[filename] != checksum:
                raise ValueError('Paired source, target or mask changed.')
        source, target, editable, protected = read_pair(manifest.parent, row)
        targets[index], weights[index], _ = supervision(source, target, editable, protected)
        if not weights[index].any():
            raise ValueError('No valid supervision pixels: '+row['id'])
        if row['split'] == 'validation':
            validation_pixels[index] = (source, target, editable, protected)
    print(json.dumps({'feature_bank_loaded': len(rows), 'training_subjects': len(subjects['train']),
                      'validation_subjects': len(subjects['validation']), 'device': device}), flush=True)
    return (torch.from_numpy(inputs).to(device), torch.from_numpy(targets).to(device),
            torch.from_numpy(weights).to(device), validation_pixels, digest(report_path))


def subject_batches(rows):
    grouped = {}
    for index, row in enumerate(rows):
        if row['split'] == 'train':
            grouped.setdefault(row['subject_id'], []).append(index)
    batches = []
    for subject in sorted(grouped):
        indices = grouped[subject]
        identity = [index for index in indices if rows[index]['pair_kind'] == 'identity']
        correction = [index for index in indices if rows[index]['pair_kind'] == 'correction']
        if len(identity) != 1 or not correction:
            raise ValueError('Each training subject requires one identity and correction pairs.')
        batches.append((identity[0], correction))
    return batches


def evaluate_field(model, bank, targets, weights, indices, variant):
    prediction = []
    total = 0.
    model.eval()
    with torch.inference_mode():
        for offset in range(0, len(indices), 16):
            batch = indices[offset:offset+16]
            output = model(variant_inputs(bank, batch, variant))
            total += field_loss(output, targets[batch], weights[batch]).item()*len(batch)
            prediction.append(output.cpu().numpy())
    return total/len(indices), np.concatenate(prediction)


def evaluate_pixels(predictions, indices, pixels, rows, limits, output):
    records = []
    output.mkdir()
    for prediction, index in zip(predictions, indices, strict=True):
        source, target, editable, protected = pixels[index]
        # Rendering support comes only from the input's masks, never from the target.
        result = render_rgb(source, dense_field(prediction, source.shape[:2]), 'dodge_burn', editable, protected)
        difference = np.abs(result.astype(np.int16)-source.astype(np.int16))
        before = float(np.abs(source.astype(np.float32)-target)[editable].mean())
        after = float(np.abs(result.astype(np.float32)-target)[editable].mean())
        path = output/(rows[index]['id']+'.png')
        save_rgb(path, result, None)
        records.append({'id': rows[index]['id'], 'subject_id': rows[index]['subject_id'],
                        'pair_kind': rows[index]['pair_kind'], 'before_mae_rgb8': before, 'after_mae_rgb8': after,
                        'mean_change_rgb8': float(difference[editable].mean()),
                        'outside_max_error': int(difference[~editable].max(initial=0)),
                        'protected_max_error': int(difference[protected].max(initial=0)),
                        'result_sha256': digest(path)})
    correction = [row for row in records if row['pair_kind'] == 'correction']
    identity = [row for row in records if row['pair_kind'] == 'identity']
    before = float(np.mean([row['before_mae_rgb8'] for row in correction]))
    after = float(np.mean([row['after_mae_rgb8'] for row in correction]))
    improvement = 1-after/before if before else 0.
    identity_mean = float(np.mean([row['mean_change_rgb8'] for row in identity]))
    identity_worst = max(row['mean_change_rgb8'] for row in identity)
    gates = {'correction': improvement >= limits['mean_correction_error_improvement_min'],
             'identity_mean': identity_mean <= limits['mean_identity_rgb8_change_max'],
             'identity_worst': identity_worst <= limits['worst_identity_mean_rgb8_change_max'],
             'outside_and_protected': all(row['outside_max_error'] == row['protected_max_error'] == 0 for row in records)}
    return {'rows': records, 'correction_mean_before_rgb8': before, 'correction_mean_after_rgb8': after,
            'correction_error_improvement': improvement, 'identity_mean_change_rgb8': identity_mean,
            'identity_worst_mean_change_rgb8': identity_worst, 'gates': gates, 'passed': all(gates.values())}


def train():
    plan_path = ROOT/'data/examples/intrinsic-field-plan-v1.json'
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    plan_sha = digest(plan_path)
    for filename, checksum in plan['code_sha256'].items():
        if digest(ROOT/filename) != checksum:
            raise ValueError('Frozen source changed: '+filename)
    directory = ROOT/'runs/intrinsic-field-learning-v1'
    directory.mkdir(exist_ok=False)
    settings = plan['training']
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    connect = socket.socket.connect
    attempts = []

    def deny_network(instance, address):
        attempts.append(str(address[0]))
        raise RuntimeError('Network disabled for local exposure decoder training.')

    socket.socket.connect = deny_network
    report = {'protocol': plan['protocol'], 'plan_sha256': plan_sha, 'device': device,
              'code_sha256': {**plan['code_sha256'], 'training/train_intrinsic_fields.py': digest(Path(__file__))},
              'completed': False, 'variants': [], 'test_inference': False, 'network_attempts': attempts,
              'professional_targets': False, 'production_enabled': False}
    try:
        bank, targets, weights, validation_pixels, cache_sha = load_bank(plan, plan_sha, device)
        report['cache_report_sha256'] = cache_sha
        rows = plan['samples']
        groups = subject_batches(rows)
        validation = [index for index, row in enumerate(rows) if row['split'] == 'validation']
        initial_states, schedules = [], []
        for variant in settings['variants']:
            output = directory/variant
            output.mkdir()
            torch.manual_seed(settings['seed'])
            rng = np.random.default_rng(settings['seed'])
            model = IntrinsicFieldNet().to(device)
            initial_states.append(state_digest(model))
            optimizer = torch.optim.AdamW(model.parameters(), lr=settings['learning_rate'], weight_decay=settings['weight_decay'])
            history = []
            best_loss, best_step, best_predictions = float('inf'), None, None
            schedule = hashlib.sha256()
            selected_counts = np.zeros(len(rows), np.int64)
            started = time.perf_counter()
            losses = []
            for step in range(settings['steps']+1):
                if step:
                    model.train()
                    batch = []
                    for position in rng.integers(0, len(groups), settings['subjects_per_batch']):
                        identity, corrections = groups[position]
                        batch.extend((identity, corrections[int(rng.integers(len(corrections)))]))
                    schedule.update(np.asarray(batch, np.int64).tobytes())
                    np.add.at(selected_counts, batch, 1)
                    optimizer.zero_grad(set_to_none=True)
                    prediction = model(variant_inputs(bank, batch, variant))
                    loss = field_loss(prediction, targets[batch], weights[batch])
                    if not torch.isfinite(loss):
                        raise ValueError('Non-finite training loss.')
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
                    losses.append(loss.item())
                if step % settings['evaluate_every'] == 0:
                    validation_loss, predictions = evaluate_field(model, bank, targets, weights, validation, variant)
                    if not np.isfinite(validation_loss) or not np.isfinite(predictions).all():
                        raise ValueError('Non-finite validation output.')
                    record = {'step': step, 'validation_field_loss': validation_loss,
                              'mean_training_field_loss': float(np.mean(losses)) if losses else None,
                              'seconds': time.perf_counter()-started}
                    losses.clear()
                    history.append(record)
                    if validation_loss < best_loss:
                        best_loss, best_step, best_predictions = validation_loss, step, predictions.copy()
                        torch.save({'architecture': 'intrinsic-field-decoder-v1', 'variant': variant,
                                    'plan_sha256': plan_sha, 'step': step, 'state': model.state_dict()}, output/'best.pt')
                    (output/'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
                    print(json.dumps({'variant': variant, **record, 'best_step': best_step}), flush=True)
            schedules.append(schedule.hexdigest())
            assert not selected_counts[validation].any()
            np.save(output/'validation-fields.npy', best_predictions, allow_pickle=False)
            metrics = evaluate_pixels(best_predictions, validation, validation_pixels, rows, plan['gates'], output/'validation')
            item = {'variant': variant, 'steps_completed': settings['steps'], 'best_step': best_step,
                    'best_validation_field_loss': best_loss, 'initial_state_sha256': initial_states[-1],
                    'sample_schedule_sha256': schedules[-1], 'parameter_count': sum(p.numel() for p in model.parameters()),
                    'training_subjects_seen': len({row['subject_id'] for index, row in enumerate(rows) if selected_counts[index]}),
                    'training_pairs_seen': int(np.count_nonzero(selected_counts)),
                    'validation_samples_used_by_optimizer': 0,
                    'checkpoint_sha256': digest(output/'best.pt'), 'history_sha256': digest(output/'history.json'),
                    'validation_fields_sha256': digest(output/'validation-fields.npy'), 'metrics': metrics}
            (output/'report.json').write_text(json.dumps(item, indent=2), encoding='utf-8')
            report['variants'].append(item)
            (directory/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            print(json.dumps({'variant': variant, 'best_step': best_step, 'improvement': metrics['correction_error_improvement'],
                              'identity_mean': metrics['identity_mean_change_rgb8'], 'passed': metrics['passed']}), flush=True)
            del model, optimizer
        assert len(set(initial_states)) == len(set(schedules)) == 1
        report['identical_initial_weights'] = report['identical_sample_schedules'] = True
        report['completed'] = True
    finally:
        socket.socket.connect = connect
        (directory/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    train()
