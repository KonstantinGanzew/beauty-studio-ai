"""Frozen train-only capacity diagnostic; no validation/test pixels or product promotion."""
import argparse
import hashlib
import json
import socket
import time

import numpy as np
import torch

from beautystudio.model_store import ROOT, digest
from training.data import local_path
from training.intrinsic_features import CHANNELS, GRID, supervision
from training.intrinsic_field_net import IntrinsicFieldNet, field_loss
from training.paired_data import read_pair
from training.train_intrinsic_fields import evaluate_field, evaluate_pixels, state_digest, subject_batches, variant_inputs

PLAN = ROOT/'data/examples/intrinsic-capacity-plan-v1.json'
OUTPUT = ROOT/'runs/intrinsic-capacity-v1'
PARENT_SHA = 'e1293d612eddca12f06b89e09f855ca20a7b065ddd792c180a8bc3f5e59d9f22'


def select_train(rows, count):
    if type(count) is not int or count < 1:
        raise ValueError('Positive training subject count required.')
    subjects = sorted({row['subject_id'] for row in rows if row['split'] == 'train'})
    if len(subjects) < count:
        raise ValueError('Insufficient training subjects.')
    selected = set(subjects[:count])
    if any(row['subject_id'] in selected and row['split'] != 'train' for row in rows):
        raise ValueError('Subject also belongs to a non-training split.')
    result = [row for row in rows if row['split'] == 'train' and row['subject_id'] in selected]
    groups = subject_batches(result)
    if len(groups) != count or any(len(corrections) != 4 for _, corrections in groups):
        raise ValueError('Expected one identity and four corrections per training subject.')
    return result


def prepare():
    parent_path = ROOT/'data/examples/intrinsic-field-plan-v1.json'
    if digest(parent_path) != PARENT_SHA or OUTPUT.exists():
        raise ValueError('Parent plan changed or outcomes already exist.')
    parent = json.loads(parent_path.read_text(encoding='utf-8'))
    paths = ['scripts/diagnose_intrinsic_learning.py', 'training/intrinsic_features.py',
             'training/intrinsic_field_net.py', 'training/train_intrinsic_fields.py',
             'training/paired_data.py', 'beautystudio/photometric.py', 'beautystudio/imaging.py']
    result = {'protocol': 'intrinsic-capacity-v1', 'parent_plan_sha256': PARENT_SHA,
              'selection': 'first sorted training subject IDs; every five input variants; no outcome-based selection',
              'subject_counts': [1, 16], 'variants': ['rgb-control', 'rgb-intrinsic'],
              'subsets': {str(count): [row['id'] for row in select_train(parent['samples'], count)] for count in (1, 16)},
              'steps': 5000, 'evaluate_every': 250, 'seed': 42, 'subjects_per_batch': 4,
              'learning_rate': .001, 'weight_decay': .0001, 'gradient_clip': 1.,
              'loss': 'unchanged intrinsic-field-v1 balanced squared exposure error plus 0.001 total variation',
              'checkpoint_selection': 'lowest training field loss, earliest on ties; includes initial zero head',
              'gates': {'mean_correction_error_improvement_min': .9, 'mean_identity_rgb8_change_max': .5,
                        'worst_identity_mean_rgb8_change_max': 1., 'outside_and_protected_max_error': 0},
              'oracle': 'target-derived 96x96 exposure field; diagnostic upper bound, not a model prediction',
              'code_sha256': {path: digest(ROOT/path) for path in paths},
              'training_only': True, 'validation_images_opened': False, 'test_images_opened': False,
              'professional_quality_verified': False, 'production_enabled': False}
    with PLAN.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({'plan_sha256': digest(PLAN), 'subjects': result['subject_counts']}), flush=True)


def load_selected(parent, rows):
    if not rows or any(row['split'] != 'train' for row in rows):
        raise ValueError('Capacity diagnostic accepts training rows only.')
    manifest = ROOT/parent['manifest']
    if digest(manifest) != parent['manifest_sha256']:
        raise ValueError('Paired source manifest changed.')
    cache = ROOT/parent['cache']['directory']
    report = json.loads((cache/'report.json').read_text(encoding='utf-8'))
    journal_path = cache/'completed.jsonl'
    if (not report['completed'] or report['plan_sha256'] != PARENT_SHA
            or report['journal_sha256'] != digest(journal_path)):
        raise ValueError('Incomplete or changed feature cache.')
    journal = [json.loads(line) for line in journal_path.read_text(encoding='utf-8').splitlines()]
    entries = {item['id']: item for item in journal}
    if len(entries) != len(journal):
        raise ValueError('Duplicate cache journal entries.')
    arrays, targets, weights, pixels, hashed = [], [], [], {}, {}
    for index, row in enumerate(rows):
        item = entries[row['id']]
        path = cache/(row['id']+'.npy')
        if (item['plan_sha256'] != PARENT_SHA or item['source_sha256'] != row['files_sha256']['image']
                or digest(path) != item['feature_sha256'] or item['target_opened'] or item['network_attempts']):
            raise ValueError('Cached feature provenance changed.')
        encoded = np.load(path, allow_pickle=False)
        if encoded.shape != (CHANNELS, GRID, GRID) or encoded.dtype != np.float32 or not np.isfinite(encoded).all():
            raise ValueError('Invalid feature array.')
        for key, checksum in row['files_sha256'].items():
            filename = row[key]
            if filename not in hashed:
                hashed[filename] = digest(local_path(manifest.parent, filename))
            if hashed[filename] != checksum:
                raise ValueError('Source, target or mask changed.')
        source, target, editable, protected = read_pair(manifest.parent, row)
        fields, support, _ = supervision(source, target, editable, protected)
        if not support.any():
            raise ValueError('No valid supervision pixels.')
        arrays.append(encoded)
        targets.append(fields)
        weights.append(support)
        pixels[index] = (source, target, editable, protected)
    return tuple(torch.from_numpy(np.stack(value)) for value in (arrays, targets, weights)), pixels


def checked_plan():
    plan = json.loads(PLAN.read_text(encoding='utf-8'))
    parent_path = ROOT/'data/examples/intrinsic-field-plan-v1.json'
    if digest(parent_path) != plan['parent_plan_sha256'] or plan['parent_plan_sha256'] != PARENT_SHA:
        raise ValueError('Frozen parent plan changed.')
    for path, checksum in plan['code_sha256'].items():
        if digest(ROOT/path) != checksum:
            raise ValueError('Frozen diagnostic code changed: '+path)
    return plan, json.loads(parent_path.read_text(encoding='utf-8'))


def run():
    plan, parent = checked_plan()
    OUTPUT.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    connect, attempts = socket.socket.connect, []

    def deny_network(instance, address):
        attempts.append(str(address[0]))
        raise RuntimeError('Network disabled for local capacity diagnostic.')

    socket.socket.connect = deny_network
    report = {'protocol': plan['protocol'], 'plan_sha256': digest(PLAN), 'completed': False,
              'device': device, 'experiments': [], 'oracles': [], 'network_attempts': attempts,
              'training_only': True, 'validation_images_opened': False, 'test_images_opened': False,
              'professional_quality_verified': False, 'production_enabled': False}
    try:
        for count in plan['subject_counts']:
            rows = select_train(parent['samples'], count)
            if [row['id'] for row in rows] != plan['subsets'][str(count)]:
                raise ValueError('Frozen subset changed.')
            tensors, pixels = load_selected(parent, rows)
            bank, targets, weights = [value.to(device) for value in tensors]
            indices, groups = list(range(len(rows))), subject_batches(rows)
            oracle_metrics = evaluate_pixels(tensors[1].numpy(), indices, pixels, rows, plan['gates'], OUTPUT/f'oracle-{count}')
            report['oracles'].append({'subjects': count, 'target_derived_not_model': True, 'metrics': oracle_metrics})
            print(json.dumps({'oracle_subjects': count, 'improvement': oracle_metrics['correction_error_improvement']}), flush=True)
            comparisons = []
            for variant in plan['variants']:
                name = f'{count}-{variant}'
                output = OUTPUT/name
                output.mkdir()
                torch.manual_seed(plan['seed'])
                rng = np.random.default_rng(plan['seed'])
                model = IntrinsicFieldNet().to(device)
                initial = state_digest(model)
                optimizer = torch.optim.AdamW(model.parameters(), lr=plan['learning_rate'], weight_decay=plan['weight_decay'])
                schedule = hashlib.sha256()
                seen = np.zeros(len(rows), np.int64)
                history, losses, gradients = [], [], []
                best, selected, saved = float('inf'), None, None
                started = time.perf_counter()
                for step in range(plan['steps']+1):
                    if step:
                        batch = []
                        for position in rng.integers(0, len(groups), plan['subjects_per_batch']):
                            identity, corrections = groups[position]
                            batch.extend((identity, corrections[int(rng.integers(len(corrections)))]))
                        schedule.update(np.asarray(batch, np.int64).tobytes())
                        np.add.at(seen, batch, 1)
                        model.train()
                        optimizer.zero_grad(set_to_none=True)
                        prediction = model(variant_inputs(bank, batch, variant))
                        loss = field_loss(prediction, targets[batch], weights[batch])
                        if not torch.isfinite(loss):
                            raise ValueError('Non-finite training loss.')
                        loss.backward()
                        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), plan['gradient_clip'], error_if_nonfinite=True)
                        optimizer.step()
                        losses.append(loss.item())
                        gradients.append(gradient.item())
                    if step % plan['evaluate_every'] == 0:
                        score, prediction = evaluate_field(model, bank, targets, weights, indices, variant)
                        if not np.isfinite(score) or not np.isfinite(prediction).all():
                            raise ValueError('Non-finite evaluation.')
                        entry = {'step': step, 'training_field_loss': score,
                                 'sampled_loss_mean': float(np.mean(losses)) if losses else None,
                                 'gradient_norm_mean_before_clip': float(np.mean(gradients)) if gradients else None,
                                 'seconds': time.perf_counter()-started}
                        history.append(entry)
                        losses.clear()
                        gradients.clear()
                        if score < best:
                            best, selected, saved = score, step, prediction.copy()
                            torch.save({'architecture': 'intrinsic-field-decoder-v1', 'variant': variant,
                                        'usage': 'train-only-capacity-diagnostic', 'plan_sha256': digest(PLAN),
                                        'step': step, 'state': model.state_dict()}, output/'best.pt')
                        (output/'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
                        print(json.dumps({'experiment': name, **entry, 'selected_step': selected}), flush=True)
                np.save(output/'training-fields.npy', saved, allow_pickle=False)
                metrics = evaluate_pixels(saved, indices, pixels, rows, plan['gates'], output/'training')
                item = {'id': name, 'subjects': count, 'variant': variant, 'steps': plan['steps'],
                        'selected_step': selected, 'selected_loss': best, 'initial_state_sha256': initial,
                        'sample_schedule_sha256': schedule.hexdigest(), 'pairs_seen': int(np.count_nonzero(seen)),
                        'metrics': metrics, 'files_sha256': {filename: digest(output/filename) for filename in
                            ('best.pt', 'history.json', 'training-fields.npy')}}
                report['experiments'].append(item)
                comparisons.append((initial, schedule.hexdigest()))
                print(json.dumps({'finished': name, 'improvement': metrics['correction_error_improvement'],
                                  'identity_change': metrics['identity_mean_change_rgb8'], 'passed': metrics['passed']}), flush=True)
                (OUTPUT/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
                del model, optimizer
            assert len(set(comparisons)) == 1
        report['completed'] = True
    finally:
        socket.socket.connect = connect
        (OUTPUT/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


def verify():
    plan, parent = checked_plan()
    report_path = OUTPUT/'report.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    assert report['completed'] and report['plan_sha256'] == digest(PLAN) and not report['network_attempts']
    assert len(report['experiments']) == 4 and len(report['oracles']) == 2
    output = ROOT/'.artifacts/intrinsic-capacity-verification-v1'
    output.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    verified = []
    for count in plan['subject_counts']:
        rows = select_train(parent['samples'], count)
        tensors, pixels = load_selected(parent, rows)
        bank, targets, weights = tensors
        indices = list(range(len(rows)))
        oracle = next(item for item in report['oracles'] if item['subjects'] == count)
        assert evaluate_pixels(targets.numpy(), indices, pixels, rows, plan['gates'], output/f'oracle-{count}') == oracle['metrics']
        groups, rng, schedule = subject_batches(rows), np.random.default_rng(plan['seed']), hashlib.sha256()
        seen = np.zeros(len(rows), np.int64)
        for _ in range(plan['steps']):
            batch = []
            for position in rng.integers(0, len(groups), plan['subjects_per_batch']):
                identity, corrections = groups[position]
                batch.extend((identity, corrections[int(rng.integers(len(corrections)))]))
            schedule.update(np.asarray(batch, np.int64).tobytes())
            np.add.at(seen, batch, 1)
        for item in (item for item in report['experiments'] if item['subjects'] == count):
            path = OUTPUT/item['id']
            for filename, checksum in item['files_sha256'].items():
                assert digest(path/filename) == checksum
            torch.manual_seed(plan['seed'])
            model = IntrinsicFieldNet().eval()
            assert state_digest(model) == item['initial_state_sha256']
            assert schedule.hexdigest() == item['sample_schedule_sha256'] and np.count_nonzero(seen) == item['pairs_seen']
            history = json.loads((path/'history.json').read_text(encoding='utf-8'))
            assert min(history, key=lambda row: row['training_field_loss'])['step'] == item['selected_step']
            assert history[-1]['step'] == plan['steps']
            payload = torch.load(path/'best.pt', weights_only=True, map_location='cpu')
            assert payload['usage'] == 'train-only-capacity-diagnostic' and payload['plan_sha256'] == digest(PLAN)
            assert payload['step'] == item['selected_step'] and payload['variant'] == item['variant']
            model.load_state_dict(payload['state'], strict=True)
            _, prediction = evaluate_field(model, bank, targets, weights, indices, item['variant'])
            saved = np.load(path/'training-fields.npy', allow_pickle=False)
            assert np.allclose(prediction, saved, atol=1e-5, rtol=1e-5)
            assert evaluate_pixels(saved, indices, pixels, rows, plan['gates'], output/item['id']) == item['metrics']
            verified.append({'id': item['id'], 'cpu_reload_max_field_error': float(np.abs(prediction-saved).max()),
                             'metrics_recomputed_exactly': True, 'initial_weights_and_schedule_recomputed': True})
    result = {**report, 'report_sha256': digest(report_path), 'verification': verified,
              'scope': 'Training-set memorization and representation capacity only; no generalization or retouch-quality claim.'}
    destination = ROOT/'docs/results/intrinsic-capacity-v1.json'
    with destination.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({'summary_sha256': digest(destination), 'verified_experiments': len(verified)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run', 'verify'))
    args = parser.parse_args()
    {'prepare': prepare, 'run': run, 'verify': verify}[args.action]()
