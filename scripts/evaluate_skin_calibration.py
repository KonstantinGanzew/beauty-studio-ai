"""Frozen five-fold detector inference with inner-only thresholds and geometric consensus."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from beautystudio.model_store import ROOT, digest
from training.blemish_candidate import load_detector
from training.data import read_rgb
from training.partial_skin import load
from training.skin_calibration import GEOMETRIC_VIEWS, calibrate, decisions, spatial_view, summarize
from training.skin_context import context_window
from training.skin_transfer import DecoderTail, frozen_digest, normalized
from training.train_partial_skin import pilot_gates
from training.train_skin_case_validation import pooled, state_digest

POLICIES = ('identity_fixed', 'mean3_fixed', 'identity_calibrated', 'mean3_calibrated')


def write(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2)


def predict(model, window, device):
    values = {}
    with torch.inference_mode():
        for name in GEOMETRIC_VIEWS:
            rgb = spatial_view(window, name)
            probability = model(normalized(rgb, device)).sigmoid()[0, 0, 192:576, 192:576].cpu().numpy()
            values[name] = spatial_view(probability, name, inverse=True)
    values['mean3'] = np.mean(np.stack(list(values.values())), axis=0, dtype=np.float64).astype(np.float32)
    return values


def run(plan_path, output):
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    assert plan['protocol'] == 'scin-threshold-consensus-v1'
    assert plan['views'] == list(GEOMETRIC_VIEWS) and plan['policies'] == list(POLICIES)
    for path, checksum in plan['code_sha256'].items():
        assert digest(ROOT / path) == checksum, 'Frozen code changed: ' + path
    previous_path = ROOT / plan['previous_report']
    assert digest(previous_path) == plan['previous_report_sha256']
    previous = json.loads(previous_path.read_text(encoding='utf-8'))
    old_plan = previous['plan']
    assert plan['folds'] == old_plan['folds'] and plan['gates'] == old_plan['gates']
    assert digest(ROOT / old_plan['manifest']) == old_plan['manifest_sha256']
    for path, checksum in previous['files_sha256'].items():
        assert digest(previous_path.parent / path) == checksum
    for path, checksum in old_plan['code_sha256'].items():
        assert digest(ROOT / path) == checksum
    _, loaded = load(ROOT / old_plan['manifest'], allow_drafts=True)
    samples = {row['id']: (row, rgb, labels) for row, rgb, labels in loaded}
    assert len(samples) == 20 and torch.cuda.is_available()
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.reset_peak_memory_stats()
    models = {device: load_detector(ROOT / old_plan['model_source']).to(device).eval().requires_grad_(False)
              for device in ('cuda', 'cpu')}
    for model in models.values():
        assert frozen_digest(model, ('dc_images_1.', 'dc_images_2.')) == previous['backbone_before_after_sha256']
    rows, folds, maximum_identity_delta, maximum_cpu_delta = [], [], 0., 0.
    for old_fold in previous['folds']:
        fold = old_fold['fold']
        folder = output / ('fold-' + str(fold['fold']))
        folder.mkdir()
        checkpoint_path = previous_path.parent / folder.name / 'selected-tail.pt'
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        assert checkpoint['roles'] == fold and checkpoint['selected_step'] == old_fold['selected_step']
        original_digest = state_digest(checkpoint['tail'])
        for model in models.values():
            tail = DecoderTail(model)
            tail.load_state_dict(checkpoint['tail'], strict=True)
            tail.install(model)
            assert state_digest(DecoderTail(model).state_dict()) == original_digest
        predictions, thresholds, comparison_rows = {}, {}, []
        for role in ('validation', 'held_out'):
            for identifier in fold[role]:
                row, rgb, labels = samples[identifier]
                path = ROOT / row['source_image']
                assert digest(path) == row['source_image_sha256']
                window, _ = context_window(read_rgb(path), row['origin_xy'], 'source', 192)
                np.testing.assert_array_equal(window[192:576, 192:576], rgb)
                values = {device: predict(model, window, device) for device, model in models.items()}
                old_row = next(record for record in old_fold['rows'] if record['id'] == identifier and record['role'] == role)
                old_file = previous_path.parent / folder.name / old_row['file']
                assert digest(old_file) == old_row['file_sha256']
                identity_delta = float(np.abs(values['cuda']['identity'] - np.load(old_file, allow_pickle=False)).max())
                maximum_identity_delta = max(maximum_identity_delta, identity_delta)
                assert identity_delta <= plan['identity_reproduction_tolerance']
                cpu_deltas = {name: float(np.abs(values['cuda'][name] - values['cpu'][name]).max())
                              for name in (*GEOMETRIC_VIEWS, 'mean3')}
                maximum_cpu_delta = max(maximum_cpu_delta, *cpu_deltas.values())
                comparison_rows.append({'id': identifier, 'role': role,
                                        'identity_reproduction_max': identity_delta, 'cpu_max_difference': cpu_deltas})
                predictions[identifier] = values
                for device, maps in values.items():
                    np.savez(folder / (identifier + '-' + device + '.npz'), **maps)
            if role == 'validation':
                for name in ('identity', 'mean3'):
                    # Held-out predictions have not been computed at this point.
                    inner_rows = [(predictions[identifier]['cuda'][name], samples[identifier][2])
                                  for identifier in fold['validation']]
                    threshold = calibrate(inner_rows, plan['calibration_pooled_max'], plan['calibration_each_max'])
                    thresholds[name] = threshold
                    observed = [summarize(probability, labels, threshold) for probability, labels in inner_rows]
                    assert pooled(observed)['retained_false_positive_rate'] <= plan['calibration_pooled_max']
                    assert max(value['retained_false_positive_rate'] for value in observed) <= plan['calibration_each_max']
                write(folder / 'thresholds.json', {'fold': fold['fold'], 'roles': fold,
                                                  'calibration_ids': fold['validation'],
                                                  'thresholds': thresholds, 'held_out_inference_started': False})
                print(json.dumps({'fold': fold['fold'], 'inner_thresholds': thresholds}), flush=True)
            for identifier in fold[role]:
                labels = samples[identifier][2]
                for device, maps in predictions[identifier].items():
                    for policy in POLICIES:
                        name, mode = policy.split('_')
                        threshold = .5 if mode == 'fixed' else thresholds[name]
                        row = {'id': identifier, 'fold': fold['fold'], 'role': role, 'device': device,
                               'policy': policy, 'threshold': threshold,
                               'counts': summarize(maps[name], labels, threshold)}
                        if device == 'cpu':
                            row['threshold_decision_differences'] = int(np.count_nonzero(
                                decisions(maps[name], threshold) != decisions(predictions[identifier]['cuda'][name], threshold)))
                        rows.append(row)
        for model in models.values():
            assert frozen_digest(model, ('dc_images_1.', 'dc_images_2.')) == previous['backbone_before_after_sha256']
            assert state_digest(DecoderTail(model).state_dict()) == original_digest
            assert not any(module.training for module in model.modules())
        body = {'fold': fold, 'selected_step': checkpoint['selected_step'],
                'selected_tail_sha256': digest(checkpoint_path), 'weights_before_after_digest': original_digest,
                'thresholds': thresholds, 'comparisons': comparison_rows}
        folds.append(body)
        write(folder / 'report.json', body)
        print(json.dumps({'completed_fold': fold['fold'], 'seconds_so_far': time.monotonic() - started}), flush=True)
    summaries = {}
    for device in ('cuda', 'cpu'):
        summaries[device] = {}
        for policy in POLICIES:
            selected = [row['counts'] for row in rows if row['device'] == device
                        and row['role'] == 'held_out' and row['policy'] == policy]
            assert len(selected) == 20
            aggregate = pooled(selected)
            gates = pilot_gates(previous['pooled_baseline'], aggregate, selected, plan['gates'])
            summaries[device][policy] = {'pooled': aggregate, 'gates': gates, 'passed': all(gates.values())}
    assert summaries['cuda']['identity_fixed']['pooled'] == previous['pooled_selected']
    report = {'completed': True, 'plan': plan, 'plan_sha256': digest(plan_path), 'folds': folds,
              'rows': rows, 'summaries': summaries, 'identity_reproduction_max': maximum_identity_delta,
              'cpu_max_difference': maximum_cpu_delta,
              'cpu_probability_tolerance_passed': maximum_cpu_delta <= plan['cpu_probability_tolerance'],
              'new_training_steps': 0, 'forward_passes_per_device': 105,
              'seconds': time.monotonic() - started, 'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
              'expert_verified': False, 'independent_external_test': False, 'production_enabled': False,
              'reserved_test_pixels_read': False,
              'files_sha256': {path.relative_to(output).as_posix(): digest(path)
                               for path in output.rglob('*') if path.is_file()}}
    write(output / 'report.json', report)
    print(json.dumps({'completed': True, 'summaries': summaries['cuda'],
                      'cpu_max_difference': maximum_cpu_delta, 'seconds': report['seconds']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allow-drafts', action='store_true')
    args = parser.parse_args()
    if not args.allow_drafts:
        parser.error('This research experiment requires explicit --allow-drafts.')
    run(args.plan, args.output)
