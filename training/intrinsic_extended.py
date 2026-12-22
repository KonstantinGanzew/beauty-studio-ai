"""Longer frozen exposure study with RGB-based, preservation-constrained checkpoint selection."""
import argparse
import hashlib
import json
import math
import socket
import time

import numpy as np
import torch

from beautystudio.model_store import ROOT, digest
from beautystudio.photometric import render_rgb
from .intrinsic_features import dense_field
from .intrinsic_field_net import IntrinsicFieldNet, field_loss
from .paired_data import read_pair
from .train_intrinsic_fields import evaluate_field, evaluate_pixels, load_bank, state_digest, subject_batches, variant_inputs

PLAN = ROOT/'data/examples/intrinsic-extended-plan-v1.json'
OUTPUT = ROOT/'runs/intrinsic-extended-v1'
PARENT = ROOT/'data/examples/intrinsic-field-plan-v1.json'
PARENT_SHA = 'e1293d612eddca12f06b89e09f855ca20a7b065ddd792c180a8bc3f5e59d9f22'


def learning_rate(step, settings):
    if not 1 <= step <= settings['steps']:
        raise ValueError('Optimizer step outside the frozen schedule.')
    warmup = settings['warmup_steps']
    if step <= warmup:
        return settings['learning_rate']*step/warmup
    fraction = (step-warmup)/(settings['steps']-warmup)
    return settings['minimum_learning_rate']+(settings['learning_rate']-settings['minimum_learning_rate'])*.5*(1+math.cos(math.pi*fraction))


def selection_metrics(predictions, indices, pixels, rows, limits):
    before, after, identity = [], [], []
    outside = protected_error = 0
    for prediction, index in zip(predictions, indices, strict=True):
        source, target, editable, protected = pixels[index]
        if source.dtype != np.uint8 or target.dtype != np.uint8:
            raise ValueError('Frozen RGB8 cohort required for selection.')
        result = render_rgb(source, dense_field(prediction, source.shape[:2]), 'dodge_burn', editable, protected)
        delta = np.abs(result.astype(np.int16)-source.astype(np.int16))
        outside = max(outside, int(delta[~editable].max(initial=0)))
        protected_error = max(protected_error, int(delta[protected].max(initial=0)))
        if rows[index]['pair_kind'] == 'identity':
            identity.append(float(delta[editable].mean()))
        else:
            before.append(float(np.abs(source.astype(np.float32)-target)[editable].mean()))
            after.append(float(np.abs(result.astype(np.float32)-target)[editable].mean()))
    if not before or not identity:
        raise ValueError('Selection requires both correction and preservation cases.')
    average_before, average_after = float(np.mean(before)), float(np.mean(after))
    identity_mean, identity_worst = float(np.mean(identity)), max(identity)
    preservation = (identity_mean <= limits['mean_identity_rgb8_change_max']
                    and identity_worst <= limits['worst_identity_mean_rgb8_change_max']
                    and outside == protected_error == 0)
    improvement = 1-average_after/average_before if average_before else 0.
    return {'correction_mean_before_rgb8': average_before, 'correction_mean_after_rgb8': average_after,
            'correction_error_improvement': improvement, 'identity_mean_change_rgb8': identity_mean,
            'identity_worst_mean_change_rgb8': identity_worst, 'outside_max_error': outside,
            'protected_max_error': protected_error, 'preservation_passed': preservation,
            'passed': preservation and improvement >= limits['mean_correction_error_improvement_min']}


def preferable(candidate, current):
    return (candidate['preservation_passed'] and
            (current is None or candidate['correction_mean_after_rgb8'] < current['correction_mean_after_rgb8']))


def prepare():
    if digest(PARENT) != PARENT_SHA or OUTPUT.exists():
        raise ValueError('Parent plan changed or outcomes already exist.')
    parent = json.loads(PARENT.read_text(encoding='utf-8'))
    capacity = ROOT/'docs/results/intrinsic-capacity-v1.json'
    assert digest(capacity) == 'b0db1aed7f6a8ef07a54fa3e57d2613bd84056bcaec583376cbe8bb5d27e65c3'
    paths = ['training/intrinsic_extended.py', 'training/intrinsic_features.py',
             'training/intrinsic_field_net.py', 'training/train_intrinsic_fields.py',
             'training/paired_data.py', 'beautystudio/photometric.py', 'beautystudio/imaging.py']
    result = {'protocol': 'intrinsic-extended-v1', 'parent_plan_sha256': PARENT_SHA,
              'capacity_summary_sha256': digest(capacity), 'variants': ['rgb-control', 'rgb-intrinsic'],
              'steps': 30000, 'evaluate_every': 2500, 'seed': 42, 'subjects_per_batch': 4,
              'warmup_steps': 500, 'learning_rate': .001, 'minimum_learning_rate': .00001,
              'weight_decay': .0001, 'gradient_clip': 1.,
              'loss': 'unchanged balanced squared exposure field plus 0.001 total variation',
              'learning_rate_schedule': 'linear warmup, then cosine to minimum; step counts include warmup',
              'checkpoint_selection': 'minimum validation correction RGB8 MAE among checkpoints passing both identity limits and exact protected/outside; earliest ties; initial zero model included',
              'gates': parent['gates'], 'training_subjects': 512, 'validation_subjects': 32,
              'train_rgb_diagnostic': 'all five pairs for first 16 sorted training subject IDs; not full training RGB statistics',
              'code_sha256': {path: digest(ROOT/path) for path in paths},
              'new_marigold_inference': False, 'test_images_opened': False,
              'validation_is_reused_development_set': True, 'professional_quality_verified': False,
              'production_enabled': False}
    with PLAN.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({'plan_sha256': digest(PLAN), 'steps_per_variant': result['steps']}), flush=True)


def checked_plan():
    plan = json.loads(PLAN.read_text(encoding='utf-8'))
    if digest(PARENT) != plan['parent_plan_sha256'] or plan['parent_plan_sha256'] != PARENT_SHA:
        raise ValueError('Parent plan changed.')
    for path, checksum in plan['code_sha256'].items():
        if digest(ROOT/path) != checksum:
            raise ValueError('Frozen source changed: '+path)
    return plan, json.loads(PARENT.read_text(encoding='utf-8'))


def train():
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
        raise RuntimeError('Network disabled for local exposure training.')

    socket.socket.connect = deny_network
    report = {'protocol': plan['protocol'], 'plan_sha256': digest(PLAN), 'parent_plan_sha256': PARENT_SHA,
              'completed': False, 'device': device, 'code_sha256': plan['code_sha256'], 'variants': [],
              'network_attempts': attempts, 'test_inference': False, 'professional_targets': False,
              'production_enabled': False, 'validation_is_reused_development_set': True}
    try:
        bank, targets, weights, validation_pixels, cache_sha = load_bank(parent, PARENT_SHA, device)
        report['cache_report_sha256'] = cache_sha
        rows = parent['samples']
        validation = [index for index, row in enumerate(rows) if row['split'] == 'validation']
        training = [index for index, row in enumerate(rows) if row['split'] == 'train']
        groups = subject_batches(rows)
        subjects = set(sorted({rows[index]['subject_id'] for index in training})[:16])
        diagnostic = [index for index in training if rows[index]['subject_id'] in subjects]
        diagnostic_pixels = {index: read_pair((ROOT/parent['manifest']).parent, rows[index]) for index in diagnostic}
        identities, schedules = [], []
        for variant in plan['variants']:
            output = OUTPUT/variant
            output.mkdir()
            torch.manual_seed(plan['seed'])
            rng = np.random.default_rng(plan['seed'])
            model = IntrinsicFieldNet().to(device)
            identities.append(state_digest(model))
            optimizer = torch.optim.AdamW(model.parameters(), lr=plan['learning_rate'], weight_decay=plan['weight_decay'])
            schedule, selected_counts = hashlib.sha256(), np.zeros(len(rows), np.int64)
            history, losses, gradients = [], [], []
            chosen, best_step, best_predictions = None, None, None
            field_best, field_step = float('inf'), None
            started = time.perf_counter()
            for step in range(plan['steps']+1):
                if step:
                    rate = learning_rate(step, plan)
                    for group in optimizer.param_groups:
                        group['lr'] = rate
                    batch = []
                    for position in rng.integers(0, len(groups), plan['subjects_per_batch']):
                        identity, corrections = groups[position]
                        batch.extend((identity, corrections[int(rng.integers(len(corrections)))]))
                    schedule.update(np.asarray(batch, np.int64).tobytes())
                    np.add.at(selected_counts, batch, 1)
                    model.train()
                    optimizer.zero_grad(set_to_none=True)
                    output_fields = model(variant_inputs(bank, batch, variant))
                    loss = field_loss(output_fields, targets[batch], weights[batch])
                    if not torch.isfinite(loss):
                        raise ValueError('Non-finite training loss.')
                    loss.backward()
                    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), plan['gradient_clip'], error_if_nonfinite=True)
                    optimizer.step()
                    losses.append(loss.item())
                    gradients.append(gradient.item())
                if step % plan['evaluate_every'] == 0:
                    score, predictions = evaluate_field(model, bank, targets, weights, validation, variant)
                    training_score, _ = evaluate_field(model, bank, targets, weights, training, variant)
                    if not np.isfinite(score) or not np.isfinite(training_score) or not np.isfinite(predictions).all():
                        raise ValueError('Non-finite evaluation.')
                    metrics = selection_metrics(predictions, validation, validation_pixels, rows, plan['gates'])
                    entry = {'step': step, 'validation_field_loss': score, 'all_training_field_loss': training_score,
                             'learning_rate': learning_rate(step, plan) if step else 0.,
                             'sampled_training_loss_mean': float(np.mean(losses)) if losses else None,
                             'gradient_norm_mean_before_clip': float(np.mean(gradients)) if gradients else None,
                             'seconds': time.perf_counter()-started, 'rgb_selection': metrics}
                    history.append(entry)
                    losses.clear()
                    gradients.clear()
                    payload = {'architecture': 'intrinsic-field-decoder-v1', 'variant': variant,
                               'plan_sha256': digest(PLAN), 'step': step, 'state': model.state_dict()}
                    if preferable(metrics, chosen):
                        chosen, best_step, best_predictions = metrics, step, predictions.copy()
                        torch.save(payload, output/'best.pt')
                    if score < field_best:
                        field_best, field_step = score, step
                        torch.save(payload, output/'field-best.pt')
                    (output/'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
                    print(json.dumps({'variant': variant, 'step': step, 'training_field_loss': training_score,
                                      'validation_field_loss': score, 'rgb_improvement': metrics['correction_error_improvement'],
                                      'preservation_passed': metrics['preservation_passed'], 'selected_step': best_step,
                                      'seconds': entry['seconds']}), flush=True)
            assert not selected_counts[validation].any() and chosen is not None
            schedules.append(schedule.hexdigest())
            np.save(output/'validation-fields.npy', best_predictions, allow_pickle=False)
            metrics = evaluate_pixels(best_predictions, validation, validation_pixels, rows, plan['gates'], output/'validation')
            for key in ('correction_mean_before_rgb8', 'correction_mean_after_rgb8', 'correction_error_improvement',
                        'identity_mean_change_rgb8', 'identity_worst_mean_change_rgb8', 'passed'):
                assert metrics[key] == chosen[key]
            selected = torch.load(output/'best.pt', map_location=device, weights_only=True)
            model.load_state_dict(selected['state'], strict=True)
            _, train_predictions = evaluate_field(model, bank, targets, weights, diagnostic, variant)
            train_metrics = evaluate_pixels(train_predictions, diagnostic, diagnostic_pixels, rows, plan['gates'], output/'training-diagnostic')
            np.save(output/'training-diagnostic-fields.npy', train_predictions, allow_pickle=False)
            item = {'variant': variant, 'steps_completed': plan['steps'], 'best_step': best_step,
                    'selection': plan['checkpoint_selection'], 'field_best_step': field_step,
                    'field_best_validation_loss': field_best, 'initial_state_sha256': identities[-1],
                    'sample_schedule_sha256': schedules[-1], 'parameter_count': sum(p.numel() for p in model.parameters()),
                    'training_subjects_seen': len({row['subject_id'] for index, row in enumerate(rows) if selected_counts[index]}),
                    'training_pairs_seen': int(np.count_nonzero(selected_counts)), 'validation_samples_used_by_optimizer': 0,
                    'checkpoint_sha256': digest(output/'best.pt'), 'history_sha256': digest(output/'history.json'),
                    'validation_fields_sha256': digest(output/'validation-fields.npy'),
                    'field_best_checkpoint_sha256': digest(output/'field-best.pt'), 'metrics': metrics,
                    'training_diagnostic_subjects': 16, 'training_diagnostic_pairs': len(diagnostic),
                    'training_diagnostic_ids': [rows[index]['id'] for index in diagnostic],
                    'training_diagnostic_fields_sha256': digest(output/'training-diagnostic-fields.npy'),
                    'training_diagnostic_metrics': train_metrics}
            report['variants'].append(item)
            (OUTPUT/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            print(json.dumps({'finished': variant, 'selected_step': best_step,
                              'improvement': metrics['correction_error_improvement'], 'passed': metrics['passed']}), flush=True)
            del model, optimizer
        assert len(set(identities)) == len(set(schedules)) == 1
        report['identical_initial_weights'] = report['identical_sample_schedules'] = True
        report['completed'] = True
    finally:
        socket.socket.connect = connect
        (OUTPUT/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'train'))
    args = parser.parse_args()
    {'prepare': prepare, 'train': train}[args.action]()
