"""Memorize one training subject to diagnose optimization; never test retouch quality."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from beautystudio.model_store import digest
from training.field_inference import evaluate_fields
from training.field_network import create_field_model
from training.license_assets import copy_license_assets
from training.paired import supervised_field_loss
from training.paired_data import read_pair, validate_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--architecture', choices=['pyramid', 'local-contrast'], default='pyramid')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--limit', type=float, default=.8)
    args = parser.parse_args()
    if args.steps < 1 or not np.isfinite([args.lr, args.limit]).all() or args.lr <= 0 or not 0 < args.limit <= 1:
        raise ValueError('Expected positive steps/lr and a field limit in (0,1].')
    if args.output.exists():
        raise ValueError('Use a new diagnostic directory.')
    data, audit = validate_pairs(args.manifest)
    if data['task'] not in ('skin_tone', 'dodge_burn'):
        raise ValueError('The diagnostic requires color/exposure pairs.')
    rows = [row for row in data['samples'] if row['split'] == 'train']
    rows = [row for row in rows if row['subject_id'] == rows[0]['subject_id']]
    if not 2 <= len(rows) <= 16 or {row['pair_kind'] for row in rows} != {'identity', 'correction'}:
        raise ValueError('First training subject needs 2..16 aligned correction/identity pairs.')
    arrays = [read_pair(args.manifest.parent, row) for row in rows]
    tile = arrays[0][0].shape[0]
    if tile < 32 or tile > 512 or tile % 8 or any(a[0].shape != (tile, tile, 3) for a in arrays):
        raise ValueError('Use square paired crops of equal size, a multiple of eight in 32..512.')
    device = torch.device(args.device)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA is unavailable.')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    architecture = 'retouch-field-pyramid-v3' if args.architecture == 'pyramid' else 'retouch-field-local-contrast-v4'
    model = create_field_model(architecture, data['task'], limit=args.limit).to(device)
    inputs = torch.from_numpy(np.stack([
        np.concatenate((source.astype(np.float32) / 255, (editable & ~protected)[..., None]), axis=-1)
        .transpose(2, 0, 1) for source, target, editable, protected in arrays])).to(device)
    targets = torch.from_numpy(np.stack([a[1].transpose(2, 0, 1) for a in arrays])).to(device).float() / 255
    args.output.mkdir(parents=True)
    copy_license_assets(data['dataset'], args.manifest.parent, args.output)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    losses, started = [], time.perf_counter()
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        loss = supervised_field_loss(inputs, targets, model(inputs), data['task'], args.limit, .001)
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite diagnostic loss.')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        losses.append(float(loss.detach()))
        if step % 100 == 99 or step == args.steps - 1:
            print(json.dumps({'step': step + 1, 'loss': losses[-1]}), flush=True)
    model.eval()
    # No flip or random crop: evaluation must use exactly the memorized inputs,
    # rather than treating an unseen orientation as a failed optimizer.
    with torch.inference_mode():
        metrics = evaluate_fields(lambda x: model(torch.from_numpy(x).to(device)).cpu().numpy(),
                                  {**data, 'samples': rows}, args.manifest.parent, 'train', tile, args.limit)
    for record in metrics['per_image']:
        record.pop('id', None)
    report = {'protocol': 'memorize-one-training-subject-v2-no-augmentation', 'diagnostic_only': True,
              'architecture': architecture, 'module': data['task'], 'subjects': 1, 'pairs': len(rows),
              'steps': args.steps, 'seed': 42, 'lr': args.lr, 'limit': args.limit, 'smoothness': .001,
              'manifest_sha256': digest(args.manifest), 'dataset_fingerprint': audit['fingerprint'],
              'dataset': data['dataset'], 'data_audit_includes_all_splits': True,
              'validation_inference_used': False, 'test_inference_used': False,
              'initial_loss': losses[0], 'final_loss': losses[-1], 'losses': losses,
              'training_metrics': metrics, 'seconds_excluding_data_audit': time.perf_counter() - started,
              'professional_quality_evaluated': False, 'production_enabled': False}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({key: metrics[key] for key in ('target_error_before', 'target_error_after', 'mean_identity_rgb_change')}))


if __name__ == '__main__':
    main()
