"""Five bounded decoder fits with separate inner selection and held-out source cases."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from beautystudio.model_store import ROOT, digest
from .blemish_candidate import FILES, load_detector
from .data import read_rgb
from .partial_skin import load
from .skin_augmentation import VIEWS, transform
from .skin_case_folds import make_folds, validate_folds
from .skin_context import context_window
from .skin_context_decoder import ContextDecoderTail, crop_features
from .skin_transfer import capture_input, frozen_digest, normalized
from .train_partial_skin import balanced_loss, metrics, pilot_gates


def state_digest(state):
    result = hashlib.sha256()
    for key, value in sorted(state.items()):
        result.update(key.encode())
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def pooled(rows):
    result = {key: sum(row[key] for row in rows) for key in
              ('candidate_pixels', 'retained_pixels', 'unknown_pixels', 'true_positive', 'false_positive')}
    result['candidate_recall'] = result['true_positive'] / result['candidate_pixels']
    result['retained_false_positive_rate'] = result['false_positive'] / result['retained_pixels']
    result['macro_candidate_recall'] = float(np.mean([row['candidate_recall'] for row in rows if row['candidate_recall'] is not None]))
    result['macro_retained_false_positive_rate'] = float(np.mean([row['retained_false_positive_rate'] for row in rows]))
    return result


def fit(tail, train, validation, plan, folder):
    """Held-out tensors and labels are intentionally not arguments to model fitting."""
    optimizer = torch.optim.AdamW(tail.parameters(), lr=plan['learning_rate'], weight_decay=plan['weight_decay'])
    schedule = np.random.default_rng(plan['seed']).integers(0, len(VIEWS), size=(plan['steps'], 13), dtype=np.int64)
    np.save(folder / 'view-schedule.npy', schedule, allow_pickle=False)
    positions = torch.arange(13, device='cuda')
    history, best, best_step, best_loss = [], None, 0, float('inf')
    for step in range(plan['steps'] + 1):
        if step:
            choices = torch.from_numpy(schedule[step - 1]).cuda()
            optimizer.zero_grad(set_to_none=True)
            logits = tail(train['features'][choices, positions], train['images'][choices, positions])
            loss = balanced_loss(logits, train['labels'][choices, positions])
            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss.')
            loss.backward()
            optimizer.step()
        if step % plan['evaluate_every'] == 0:
            record = {'step': step}
            with torch.no_grad():
                for split, data in (('train', train), ('validation', validation)):
                    logits = tail(data['features'][0], data['images'][0])
                    record[split] = {'balanced_bce': float(balanced_loss(logits, data['labels'][0])),
                                     **metrics(logits.sigmoid().cpu().numpy(), data['labels'][0].cpu().numpy())}
            history.append(record)
            if record['validation']['balanced_bce'] < best_loss:
                best_loss, best_step = record['validation']['balanced_bce'], step
                best = {key: value.detach().cpu().clone() for key, value in tail.state_dict().items()}
            (folder / 'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
            if step % 500 == 0:
                print(json.dumps({'fold': folder.name, 'step': step, 'inner_validation_bce': record['validation']['balanced_bce']}), flush=True)
    tail.load_state_dict(best, strict=True)
    return best, best_step, history


def run(plan_path, output):
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    if plan['protocol'] != 'scin-case-held-out-v1' or tuple(plan['views']) != VIEWS or plan['halo'] != 192 or plan['threshold'] != .5:
        raise ValueError('Unsupported case-held-out protocol.')
    validate_folds(plan['samples'], plan['folds'])
    if make_folds(plan['samples'], plan['split_seed']) != plan['folds']:
        raise ValueError('The fixed fold assignment changed.')
    for name, checksum in plan['code_sha256'].items():
        if digest(ROOT / name) != checksum:
            raise ValueError('Frozen source changed: ' + name)
    for name, checksum in ((plan['manifest'], plan['manifest_sha256']), (plan['reference_report'], plan['reference_report_sha256'])):
        if digest(ROOT / name) != checksum:
            raise ValueError('Frozen data or baseline report changed.')
    previous_path = ROOT / plan['reference_report']
    previous = json.loads(previous_path.read_text(encoding='utf-8'))
    _, samples = load(ROOT / plan['manifest'], allow_drafts=True)
    samples = sorted(samples, key=lambda value: value[0]['id'])
    metadata = {row['id']: row for row in plan['samples']}
    for row, _, labels in samples:
        assert row['case_id'] == metadata[row['id']]['case_id']
        assert row['source_image_sha256'] == metadata[row['id']]['source_image_sha256']
        assert int((labels == 1).sum()) == metadata[row['id']]['candidate_pixels']
        assert int((labels == 0).sum()) == metadata[row['id']]['retained_pixels']
    if len(samples) != 20 or not torch.cuda.is_available():
        raise RuntimeError('This bounded training protocol requires twenty cases and CUDA.')
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.manual_seed(plan['seed'])
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.reset_peak_memory_stats()
    model = load_detector(ROOT / plan['model_source']).cuda().eval().requires_grad_(False)
    backbone = frozen_digest(model, ('dc_images_1.', 'dc_images_2.'))
    initial_tail = ContextDecoderTail(model).cuda()
    assert sum(value.numel() for value in initial_tail.parameters()) == plan['trainable_parameters']
    initial_state = {key: value.detach().cpu().clone() for key, value in initial_tail.state_dict().items()}
    initial_state_sha = state_digest(initial_state)
    bank, initial_max, baseline_max = {}, 0., 0.
    for index, (row, rgb, labels) in enumerate(samples):
        source = ROOT / row['source_image']
        assert digest(source) == row['source_image_sha256']
        window, _ = context_window(read_rgb(source), row['origin_xy'], 'source', 192)
        np.testing.assert_array_equal(window[192:576, 192:576], rgb)
        expanded = np.pad(labels, ((192, 192), (192, 192)), constant_values=255)
        for view_index, name in enumerate(VIEWS):
            pixels, full_marks = transform(window, expanded, name)
            center, marks = transform(rgb, labels, name)
            np.testing.assert_array_equal(pixels[192:576, 192:576], center)
            np.testing.assert_array_equal(full_marks[192:576, 192:576], marks)
            image = normalized(pixels, 'cuda')
            feature, baseline = capture_input(model, image, 'dc_images_2')
            values = {'features': crop_features(feature), 'images': image[..., 192:576, 192:576].contiguous(),
                      'labels': torch.from_numpy(marks.copy())[None, None].cuda()}
            if not bank:
                bank = {key: torch.empty((5, 20, *value.shape[1:]), dtype=value.dtype, device='cuda') for key, value in values.items()}
            for key, value in values.items():
                bank[key][view_index, index].copy_(value[0])
            with torch.no_grad():
                observed = initial_tail(values['features'], values['images'])
                initial_max = max(initial_max, float((observed - baseline[..., 192:576, 192:576]).abs().max()))
            if name == 'identity':
                probability = baseline.sigmoid()[..., 192:576, 192:576].squeeze().cpu().numpy()
                filename = row['id'] + '-baseline.npy'
                old_file = previous_path.parent / filename
                assert digest(old_file) == previous['files_sha256'][filename]
                baseline_max = max(baseline_max, float(np.abs(probability - np.load(old_file, allow_pickle=False)).max()))
                np.save(output / filename, probability, allow_pickle=False)
        print(json.dumps({'cached_case': row['id'], 'views': 5}), flush=True)
    if initial_max > plan['cached_full_logit_tolerance'] or baseline_max > plan['baseline_reproduction_probability_tolerance']:
        raise ValueError('Pre-training baseline reproduction failed.')
    cache_seconds = time.monotonic() - started
    ids = {row['id']: index for index, (row, _, _) in enumerate(samples)}
    reports = []
    held_out_rows = []
    for fold in plan['folds']:
        begin = time.monotonic()
        folder = output / ('fold-' + str(fold['fold']))
        folder.mkdir()
        tail = ContextDecoderTail(model).cuda()
        # Full-model head may hold the previous fold for its final inference.
        # Reset explicitly before any fit to prevent cross-fold warm-start leakage.
        tail.load_state_dict(initial_state, strict=True)
        assert state_digest(tail.state_dict()) == initial_state_sha
        train_indexes = torch.tensor([ids[name] for name in fold['train']], device='cuda')
        validation_indexes = torch.tensor([ids[name] for name in fold['validation']], device='cuda')
        train = {key: value.index_select(1, train_indexes) for key, value in bank.items()}
        validation = {key: value[:1].index_select(1, validation_indexes) for key, value in bank.items()}
        best, selected_step, history = fit(tail, train, validation, plan, folder)
        del train, validation
        tail.install(model)
        rows, cached_max = [], 0.
        with torch.no_grad():
            for role in ('validation', 'held_out'):
                for identifier in fold[role]:
                    index = ids[identifier]
                    row, _, labels = samples[index]
                    window, _ = context_window(read_rgb(ROOT / row['source_image']), row['origin_xy'], 'source', 192)
                    probability = model(normalized(window, 'cuda')).sigmoid()[..., 192:576, 192:576].squeeze().cpu().numpy()
                    cached = tail(bank['features'][0, index:index + 1], bank['images'][0, index:index + 1]).sigmoid().squeeze().cpu().numpy()
                    cached_max = max(cached_max, float(np.abs(probability - cached).max()))
                    destination = folder / (identifier + '-' + role + '.npy')
                    np.save(destination, probability, allow_pickle=False)
                    baseline = np.load(output / (identifier + '-baseline.npy'), allow_pickle=False)
                    record = {'id': identifier, 'role': role, 'fold': fold['fold'], 'file': destination.name,
                              'file_sha256': digest(destination), 'baseline': metrics(baseline, labels),
                              'selected': metrics(probability, labels)}
                    rows.append(record)
                    if role == 'held_out':
                        held_out_rows.append(record)
        if cached_max > plan['selected_cached_probability_tolerance'] or frozen_digest(model, ('dc_images_1.', 'dc_images_2.')) != backbone:
            raise ValueError('Cached/full inference or frozen-backbone check failed.')
        assert not any(module.training for module in model.modules())
        outer = [row for row in rows if row['role'] == 'held_out']
        selected_metrics = pooled([row['selected'] for row in outer])
        baseline_metrics = pooled([row['baseline'] for row in outer])
        gates = pilot_gates(baseline_metrics, selected_metrics, [row['selected'] for row in outer], plan['gates'])
        torch.save({'architecture': 'modelscope-native-context-decoder-v1', 'tail': best,
                    'base_checkpoint_sha256': FILES['joint_20210926.pth'][1], 'plan_sha256': digest(plan_path),
                    'fold': fold['fold'], 'selected_step': selected_step, 'roles': fold}, folder / 'selected-tail.pt')
        body = {'completed': True, 'fold': fold, 'history': history, 'selected_step': selected_step,
                'initial_tail_sha256': initial_state_sha, 'selected_cached_full_max_probability_difference': cached_max,
                'rows': rows, 'held_out_selected': selected_metrics, 'held_out_baseline': baseline_metrics,
                'pilot_gates': gates, 'seconds': time.monotonic() - begin,
                'files_sha256': {path.name: digest(path) for path in folder.iterdir() if path.is_file()}}
        with (folder / 'report.json').open('x', encoding='utf-8') as stream:
            json.dump(body, stream, indent=2)
        reports.append(body)
        print(json.dumps({'completed_fold': fold['fold'], 'selected_step': selected_step,
                          'held_out': selected_metrics, 'seconds': body['seconds']}), flush=True)
        del tail
    assert len(held_out_rows) == len({row['id'] for row in held_out_rows}) == 20
    selected = pooled([row['selected'] for row in held_out_rows])
    baseline = pooled([row['baseline'] for row in held_out_rows])
    gates = pilot_gates(baseline, selected, [row['selected'] for row in held_out_rows], plan['gates'])
    result = {'completed': True, 'plan': plan, 'plan_sha256': digest(plan_path), 'folds': reports,
              'held_out_rows': held_out_rows, 'pooled_selected': selected, 'pooled_baseline': baseline,
              'pilot_gates': gates, 'pilot_passed': all(gates.values()), 'initial_tail_sha256': initial_state_sha,
              'initial_cached_full_max_logit_difference': initial_max, 'baseline_reproduction_max_probability_difference': baseline_max,
              'backbone_before_after_sha256': backbone, 'cache_seconds': cache_seconds,
              'seconds': time.monotonic() - started, 'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
              'torch': torch.__version__, 'expert_verified': False, 'independent_external_test': False,
              'production_enabled': False, 'reserved_test_pixels_read': False,
              'files_sha256': {path.relative_to(output).as_posix(): digest(path) for path in output.rglob('*') if path.is_file()}}
    with (output / 'report.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({'completed': True, 'pooled': selected, 'gates': gates, 'seconds': result['seconds']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--partial-research', action='store_true')
    parser.add_argument('--allow-drafts', action='store_true')
    args = parser.parse_args()
    if not args.partial_research or not args.allow_drafts:
        parser.error('Explicit --partial-research --allow-drafts are required.')
    run(args.plan, args.output)
