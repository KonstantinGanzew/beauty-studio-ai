"""Frozen-backbone local transfer pilot; explicit draft research mode required."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from beautystudio.model_store import ROOT, digest
from .blemish_candidate import FILES, load_detector
from .partial_skin import load


def balanced_loss(logits, labels):
    """Only known pixels contribute, regardless of unknown area or values there."""
    positive, retained = labels == 1, labels == 0
    if not positive.any() or not retained.any():
        raise ValueError('Both known classes are required for balanced loss.')
    return (F.softplus(-logits[positive]).mean() + F.softplus(logits[retained]).mean()) / 2


def metrics(probability, labels, threshold=.5):
    positive, retained = labels == 1, labels == 0
    predictions = probability >= threshold
    tp, fp = int(np.sum(predictions & positive)), int(np.sum(predictions & retained))
    p, n = int(positive.sum()), int(retained.sum())
    return {'candidate_pixels': p, 'retained_pixels': n, 'unknown_pixels': int((labels == 255).sum()),
            'true_positive': tp, 'false_positive': fp,
            'candidate_recall': tp/p if p else None,
            'retained_false_positive_rate': fp/n if n else None,
            'unknown_prediction_fraction': float(predictions[labels == 255].mean()) if (labels == 255).any() else None}


def backbone_digest(model):
    result = hashlib.sha256()
    for key, tensor in model.state_dict().items():
        if not key.startswith('dc_images_1.'):
            result.update(key.encode('utf-8'))
            result.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def evaluate(head, features, labels):
    with torch.no_grad():
        logits = F.linear(features, head.weight.reshape(1, -1), head.bias).ravel()
        return {'balanced_bce': float(balanced_loss(logits, labels)),
                **metrics(logits.sigmoid().cpu().numpy(), labels.cpu().numpy())}


def pilot_gates(baseline, selected, validation_rows, limits):
    return {
        'candidate_recall': selected['candidate_recall'] >= limits['validation_candidate_recall_min'],
        'retained_false_positives': selected['retained_false_positive_rate'] <= limits['validation_retained_false_positive_rate_max'],
        'each_crop_retained_false_positives': all(
            row['retained_false_positive_rate'] is not None
            and row['retained_false_positive_rate'] <= limits['each_validation_crop_retained_false_positive_rate_max']
            for row in validation_rows),
        'recall_improvement': selected['candidate_recall'] - baseline['candidate_recall'] >= limits['validation_recall_gain_over_baseline_min']}


def train(plan_path, output, *, partial_research=False, allow_drafts=False, device='auto'):
    if not partial_research:
        raise ValueError('This is a sparse-label pilot; explicit --partial-research is required.')
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    if plan['protocol'] != 'scin-partial-head-transfer-v1':
        raise ValueError('Unsupported training protocol.')
    manifest_path = ROOT / plan['manifest']
    if digest(manifest_path) != plan['manifest_sha256']:
        raise ValueError('Frozen training manifest changed.')
    manifest, samples = load(manifest_path, allow_drafts=allow_drafts)
    if any(rgb.shape != (384, 384, 3) for _, rgb, _ in samples):
        raise ValueError('This frozen pilot requires native 384px crops.')
    if plan['optimizer'] != 'Adam' or plan['threshold'] != .5:
        raise ValueError('This protocol implements Adam and a fixed 0.5 threshold.')
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.manual_seed(plan['seed'])
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    selected_device = ('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
    if selected_device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('Requested CUDA is unavailable; choose cpu or auto.')
    model = load_detector(ROOT / plan['model_source']).to(selected_device).eval()
    model.requires_grad_(False)
    backbone_before = backbone_digest(model)
    head = torch.nn.Conv2d(67, 1, 1).to(selected_device)
    head.load_state_dict(model.dc_images_1.state_dict(), strict=True)
    features_by_split = {'train': [], 'validation': []}
    labels_by_split = {'train': [], 'validation': []}
    baseline_full, captured = {}, []

    def capture(_module, inputs):
        captured.append(inputs[0].detach())

    hook = model.dc_images_1.register_forward_pre_hook(capture)
    with torch.no_grad():
        for row, rgb, labels in samples:
            image = torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].to(selected_device).float()/127.5-1
            logits = model(image)
            feature = captured.pop().squeeze(0).permute(1, 2, 0)
            known = torch.from_numpy(labels != 255).to(selected_device)
            features_by_split[row['split']].append(feature[known].clone())
            labels_by_split[row['split']].append(torch.from_numpy(labels[labels != 255].copy()).to(selected_device))
            baseline_full[row['id']] = logits.sigmoid().squeeze().cpu().numpy()
    hook.remove()
    features = {key: torch.cat(values) for key, values in features_by_split.items()}
    targets = {key: torch.cat(values) for key, values in labels_by_split.items()}
    optimizer = torch.optim.Adam(head.parameters(), lr=plan['learning_rate'])
    history, best, best_step, best_loss = [], None, 0, float('inf')
    for step in range(plan['steps']+1):
        if step:
            optimizer.zero_grad(set_to_none=True)
            logits = F.linear(features['train'], head.weight.reshape(1, -1), head.bias).ravel()
            loss = balanced_loss(logits, targets['train'])
            loss.backward()
            optimizer.step()
        if step % plan['evaluate_every'] == 0 or step == plan['steps']:
            record = {'step': step, **{key: evaluate(head, features[key], targets[key]) for key in features}}
            if not np.isfinite(record['validation']['balanced_bce']):
                raise ValueError('Non-finite training loss.')
            history.append(record)
            if record['validation']['balanced_bce'] < best_loss:
                best_loss, best_step = record['validation']['balanced_bce'], step
                best = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
            (output / 'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
            print(json.dumps(record), flush=True)
    model.dc_images_1.load_state_dict(best, strict=True)
    head.load_state_dict(best, strict=True)
    selected_metrics = {key: evaluate(head, features[key], targets[key]) for key in features}
    rows = []
    max_cache_difference = 0.
    with torch.no_grad():
        for row, rgb, labels in samples:
            image = torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].to(selected_device).float()/127.5-1
            probability = model(image).sigmoid().squeeze().cpu().numpy()
            if not np.isfinite(probability).all():
                raise ValueError('Non-finite neural output.')
            np.save(output / (row['id']+'-baseline.npy'), baseline_full[row['id']])
            np.save(output / (row['id']+'-selected.npy'), probability)
            rows.append({'id': row['id'], 'split': row['split'],
                         'baseline': metrics(baseline_full[row['id']], labels),
                         'selected': metrics(probability, labels)})
        # Actual CPU inference on one validation crop checks the selected full network.
        cpu_row, cpu_rgb, _ = next(item for item in samples if item[0]['split'] == 'validation')
        expected = np.load(output / (cpu_row['id']+'-selected.npy'), allow_pickle=False)
        model.cpu()
        cpu_probability = model(torch.from_numpy(cpu_rgb.copy()).permute(2, 0, 1)[None].float()/127.5-1).sigmoid().squeeze().numpy()
        cpu_check = {'id': cpu_row['id'], 'reference_device': selected_device,
                     'max_probability_difference': float(np.abs(expected-cpu_probability).max()),
                     'threshold_disagreements': int(np.sum((expected >= .5) != (cpu_probability >= .5)))}
    # Full-map and cached-head aggregate metrics must agree at the fixed threshold.
    for split in features:
        relevant = [row['selected'] for row in rows if row['split'] == split]
        for key in ('true_positive', 'false_positive'):
            max_cache_difference = max(max_cache_difference, abs(sum(r[key] for r in relevant)-selected_metrics[split][key]))
    if max_cache_difference:
        raise ValueError('Cached classifier and full-network threshold metrics disagree.')
    backbone_after = backbone_digest(model)
    if backbone_before != backbone_after or any(module.training for module in model.modules()):
        raise ValueError('Frozen network or BatchNorm state changed.')
    torch.save({'architecture': 'modelscope-detection-unet-native-384-head-v1',
                'head': best, 'base_checkpoint_sha256': FILES['joint_20210926.pth'][1],
                'plan_sha256': digest(plan_path), 'selected_step': best_step}, output / 'selected-head.pt')
    gates = pilot_gates(history[0]['validation'], selected_metrics['validation'],
                        [row['selected'] for row in rows if row['split'] == 'validation'], plan['gates'])
    code = ['training/train_partial_skin.py', 'training/partial_skin.py', 'training/blemish_network.py',
            'training/blemish_candidate.py']
    report = {'protocol': plan['protocol'], 'plan': plan, 'plan_sha256': digest(plan_path),
              'manifest_sha256': digest(manifest_path), 'seed_sha256': manifest['seed_sha256'],
              'code_sha256': {name: digest(ROOT / name) for name in code},
              'base_artifacts_sha256': {name: value[1] for name, value in FILES.items()},
              'device': selected_device, 'torch': torch.__version__, 'trainable_parameters': sum(p.numel() for p in head.parameters()),
              'backbone_before_sha256': backbone_before, 'backbone_after_sha256': backbone_after,
              'selected_step': best_step, 'history': history, 'selected': selected_metrics, 'rows': rows,
              'cpu_check': cpu_check, 'cached_vs_full_threshold_count_difference': max_cache_difference,
              'pilot_gates': gates, 'pilot_passed': all(gates.values()), 'expert_verified': False,
              'independent_test': False, 'production_enabled': False,
              'reserved_test_pixels_read_in_this_pilot': False, 'allow_drafts': allow_drafts,
              'seconds': time.monotonic()-started,
              'files_sha256': {p.name: digest(p) for p in output.iterdir() if p.is_file()}}
    (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'selected_step': best_step, 'pilot_gates': gates, 'cpu_check': cpu_check,
                      'seconds': report['seconds']}), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--partial-research', action='store_true')
    parser.add_argument('--allow-drafts', action='store_true')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()
    train(args.plan, args.output, partial_research=args.partial_research,
          allow_drafts=args.allow_drafts, device=args.device)
