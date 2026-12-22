"""Adapt a genuine spatial neural decoder using sparse labels and frozen provenance."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from beautystudio.model_store import ROOT, digest
from .blemish_candidate import FILES, load_detector
from .partial_skin import load
from .skin_transfer import DecoderTail, capture_input, frozen_digest, normalized
from .train_partial_skin import balanced_loss, metrics, pilot_gates


def train(plan_path, output, *, partial_research=False, allow_drafts=False, device='auto'):
    if not partial_research:
        raise ValueError('Explicit --partial-research required.')
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    if plan['protocol'] != 'scin-spatial-decoder-v1' or plan['optimizer'] != 'AdamW' or plan['threshold'] != .5:
        raise ValueError('Unsupported spatial decoder protocol.')
    manifest_path = ROOT/plan['manifest']
    if digest(manifest_path) != plan['manifest_sha256']:
        raise ValueError('Frozen dataset changed.')
    _, samples = load(manifest_path, allow_drafts=allow_drafts)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.manual_seed(plan['seed'])
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
    model = load_detector(ROOT/plan['model_source']).to(device).eval().requires_grad_(False)
    allowed = ('dc_images_1.', 'dc_images_2.')
    before = frozen_digest(model, allowed)
    tail = DecoderTail(model).to(device)
    if sum(p.numel() for p in tail.parameters()) != plan['trainable_parameters']:
        raise ValueError('Unexpected adapted parameter count.')
    cache = {key: {'features': [], 'images': [], 'labels': []} for key in ('train', 'validation')}
    initial_max = 0.
    for row, rgb, labels in samples:
        if rgb.shape != (384, 384, 3):
            raise ValueError('Expected native 384px crops.')
        image = normalized(rgb, device)
        feature, baseline = capture_input(model, image, 'dc_images_2')
        with torch.no_grad():
            initial_max = max(initial_max, float(torch.abs(tail(feature, image)-baseline).max()))
        group = cache[row['split']]
        group['features'].append(feature.clone())
        group['images'].append(image)
        group['labels'].append(torch.from_numpy(labels.copy())[None, None].to(device))
        np.save(output/(row['id']+'-baseline.npy'), baseline.sigmoid().squeeze().cpu().numpy())
    if initial_max > 1e-6:
        raise ValueError('Cached decoder does not reproduce original full model.')
    cache = {key: {name: torch.cat(values) for name, values in group.items()} for key, group in cache.items()}
    optimizer = torch.optim.AdamW(tail.parameters(), lr=plan['learning_rate'], weight_decay=plan['weight_decay'])
    history, best, best_step, best_loss = [], None, 0, float('inf')
    for step in range(plan['steps']+1):
        if step:
            optimizer.zero_grad(set_to_none=True)
            data = cache['train']
            logits = tail(data['features'], data['images'])
            loss = balanced_loss(logits, data['labels'])
            loss.backward()
            optimizer.step()
        if step % plan['evaluate_every'] == 0 or step == plan['steps']:
            record = {'step': step}
            with torch.no_grad():
                for split, data in cache.items():
                    logits = tail(data['features'], data['images'])
                    record[split] = {'balanced_bce': float(balanced_loss(logits, data['labels'])),
                                     **metrics(logits.sigmoid().cpu().numpy(), data['labels'].cpu().numpy())}
            if not np.isfinite(record['validation']['balanced_bce']):
                raise ValueError('Non-finite training loss.')
            history.append(record)
            if record['validation']['balanced_bce'] < best_loss:
                best_loss, best_step = record['validation']['balanced_bce'], step
                best = {key: value.detach().cpu().clone() for key, value in tail.state_dict().items()}
            (output/'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
            print(json.dumps(record), flush=True)
    tail.load_state_dict(best, strict=True)
    tail.install(model)
    rows = []
    with torch.no_grad():
        for row, rgb, labels in samples:
            probability = model(normalized(rgb, device)).sigmoid().squeeze().cpu().numpy()
            if not np.isfinite(probability).all():
                raise ValueError('Non-finite output.')
            np.save(output/(row['id']+'-selected.npy'), probability)
            baseline = np.load(output/(row['id']+'-baseline.npy'), allow_pickle=False)
            rows.append({'id': row['id'], 'split': row['split'], 'baseline': metrics(baseline, labels),
                         'selected': metrics(probability, labels)})
    after = frozen_digest(model, allowed)
    if before != after or any(module.training for module in model.modules()) or any(module.training for module in tail.modules()):
        raise ValueError('Frozen weights, BatchNorm buffers or eval mode changed.')
    selected_record = next(row for row in history if row['step'] == best_step)
    differences = {}
    for split in cache:
        differences[split] = {key: sum(row['selected'][key] for row in rows if row['split'] == split)-selected_record[split][key]
                              for key in ('true_positive', 'false_positive')}
    # Batched and single-image CUDA convolution algorithms can differ near threshold.
    # Pilot gates use actual full-model single-image outputs, never cached-batch counts.
    validation = [row['selected'] for row in rows if row['split'] == 'validation']
    p, n = sum(row['candidate_pixels'] for row in validation), sum(row['retained_pixels'] for row in validation)
    actual = {'candidate_recall': sum(row['true_positive'] for row in validation)/p,
              'retained_false_positive_rate': sum(row['false_positive'] for row in validation)/n}
    gates = pilot_gates(history[0]['validation'], actual, validation, plan['gates'])
    torch.save({'architecture': 'modelscope-native-spatial-decoder-v1', 'tail': best,
                'base_checkpoint_sha256': FILES['joint_20210926.pth'][1], 'plan_sha256': digest(plan_path),
                'selected_step': best_step}, output/'selected-tail.pt')
    code = ['training/train_skin_decoder.py', 'training/skin_transfer.py', 'training/partial_skin.py', 'training/train_partial_skin.py']
    report = {'protocol': plan['protocol'], 'plan': plan, 'plan_sha256': digest(plan_path),
              'manifest_sha256': digest(manifest_path), 'device': device, 'torch': torch.__version__,
              'trainable_parameters': sum(p.numel() for p in tail.parameters()), 'selected_step': best_step,
              'initial_cached_full_max_logit_difference': initial_max,
              'backbone_before_sha256': before, 'backbone_after_sha256': after,
              'history': history, 'selected': selected_record, 'actual_validation': actual,
              'batch_vs_single_threshold_count_differences': differences,
              'rows': rows, 'pilot_gates': gates, 'pilot_passed': all(gates.values()),
              'expert_verified': False, 'independent_test': False, 'production_enabled': False,
              'reserved_test_pixels_read_in_this_pilot': False, 'allow_drafts': allow_drafts,
              'code_sha256': {name: digest(ROOT/name) for name in code}, 'seconds': time.monotonic()-started,
              'files_sha256': {p.name: digest(p) for p in output.iterdir() if p.is_file()}}
    (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'selected_step': best_step, 'actual_validation': actual, 'gates': gates, 'seconds': report['seconds']}))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--partial-research', action='store_true')
    parser.add_argument('--allow-drafts', action='store_true')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()
    train(args.plan, args.output, partial_research=args.partial_research, allow_drafts=args.allow_drafts, device=args.device)
