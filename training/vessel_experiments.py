"""Fixed-data vessel ablations: raw/contrast input and batch/per-crop supervision."""
import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from beautystudio.model_store import ROOT, digest
from .train_vessels import evaluate
from .vessel_annotations import load_patches
from .vessel_contrast import ARCHITECTURE as CONTRAST_ARCHITECTURE, ContrastVesselNet, patch_hard_loss
from .vessel_network import ARCHITECTURE as RAW_ARCHITECTURE, VesselNet, partial_loss, training_crop

SOURCES = ('training/vessel_network.py', 'training/vessel_annotations.py', 'training/train_vessels.py',
           'training/vessel_contrast.py', 'training/vessel_experiments.py')


def train(args):
    if not args.partial_research or args.architecture not in ('raw', 'contrast') or args.objective not in ('batch', 'patch-hard'):
        raise ValueError('Select an explicit partial research experiment.')
    if args.steps < 1 or not 1 <= args.batch <= 32 or args.evaluate_every < 1 or not 0 < args.learning_rate <= .01:
        raise ValueError('Invalid experiment parameters.')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable.')
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    generator = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    patches = load_patches(args.manifest, args.annotations)
    train_patches, val_patches = ([p for p in patches if p.split == split] for split in ('train', 'val'))
    for subset in (train_patches, val_patches):
        if not any((p.labels == 1).any() for p in subset) or not any((p.labels == 0).any() for p in subset):
            raise ValueError('Each split must contain both observed classes.')
    if any(min(p.labels.shape) < 128 or max(p.labels.shape) > 256 for p in patches):
        raise ValueError('Experiment crop sides must be between 128 and 256 pixels.')
    args.output.mkdir(parents=True, exist_ok=False)
    source_hashes = {name: digest(ROOT / name) for name in SOURCES}
    for name in SOURCES:
        target = args.output / 'source-snapshot' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    shutil.copyfile(args.manifest, args.output / 'source-manifest.json')
    shutil.copyfile(args.annotations, args.output / 'partial-annotations.json')
    factory = ContrastVesselNet if args.architecture == 'contrast' else VesselNet
    architecture = CONTRAST_ARCHITECTURE if args.architecture == 'contrast' else RAW_ARCHITECTURE
    model = factory().to(device)
    objective = patch_hard_loss if args.objective == 'patch-hard' else partial_loss
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    configuration = {'architecture': architecture, 'objective': args.objective, 'hard_negative_fraction': .25 if args.objective == 'patch-hard' else None,
                     'manifest_sha256': digest(args.manifest), 'annotation_sha256': digest(args.annotations),
                     'seed': args.seed, 'batch': args.batch, 'learning_rate': args.learning_rate, 'tile': 128,
                     'device': str(device), 'parameters': sum(p.numel() for p in model.parameters()),
                     'source_hashes_at_run': source_hashes, 'training_sources': sorted({p.source_id for p in train_patches}),
                     'validation_sources': sorted({p.source_id for p in val_patches}),
                     'selection_criterion': 'Unchanged mean-patch balanced partial loss, including untrained step zero.',
                     'expert_verified': False, 'subject_disjointness_verified': False, 'production_enabled': False}
    (args.output / 'configuration.json').write_text(json.dumps(configuration, indent=2), encoding='utf-8')
    initial = evaluate(model, val_patches, device)
    history = [{'step': 0, 'validation': initial}]
    best_loss, best_step = initial['mean_patch_partial_loss'], 0
    torch.save({'configuration': configuration, 'step': 0, 'model': model.state_dict(), 'validation': initial}, args.output / 'best.pt')
    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        model.train()
        chosen = [train_patches[int(generator.integers(len(train_patches)))] for _ in range(args.batch)]
        samples = [training_crop(patch, generator) for patch in chosen]
        images = torch.from_numpy(np.stack([sample[0] for sample in samples])).to(device)
        labels = torch.from_numpy(np.stack([sample[1] for sample in samples])).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model(images), labels)
        if not torch.isfinite(loss):
            raise ValueError('Non-finite training loss; previous checkpoints retained.')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        if step % args.evaluate_every == 0 or step == args.steps:
            validation = evaluate(model, val_patches, device)
            history.append({'step': step, 'training_batch_loss': float(loss.detach()), 'validation': validation,
                            'elapsed_seconds': time.perf_counter() - start})
            state = {'configuration': configuration, 'step': step, 'model': model.state_dict(),
                     'optimizer': optimizer.state_dict(), 'numpy_generator_state': generator.bit_generator.state,
                     'torch_rng_state': torch.get_rng_state(), 'validation': validation}
            torch.save(state, args.output / 'last.pt')
            if validation['mean_patch_partial_loss'] < best_loss:
                best_loss, best_step = validation['mean_patch_partial_loss'], step
                torch.save(state, args.output / 'best.pt')
            (args.output / 'history.json').write_text(json.dumps(history, indent=2, allow_nan=False), encoding='utf-8')
            print(json.dumps({'step': step, 'validation_loss': validation['mean_patch_partial_loss'],
                              'partial_f1_05': validation['thresholds']['0.5']['f1_on_labelled_pixels'],
                              'best_step': best_step}), flush=True)
    if source_hashes != {name: digest(ROOT / name) for name in SOURCES}:
        raise ValueError('Source code changed during the experiment.')
    best = torch.load(args.output / 'best.pt', map_location=device, weights_only=True)
    model.load_state_dict(best['model'], strict=True)
    report = {'protocol': 'partial-vessel-ablation-v2', **configuration, 'steps_completed': args.steps,
              'best_step': best_step, 'training': evaluate(model, train_patches, device),
              'validation': evaluate(model, val_patches, device), 'training_performed': True,
              'reserved_source_loaded': False, 'independent_test_performed': False,
              'professional_quality_evaluated': False, 'rgb_processing_performed': False,
              'limitations': 'Sparse assistant labels; one reused validation source, not independent test. '
              'Unknown pixels have no ground truth. No full-image precision or retouch-quality claim.'}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'completed': True, 'best_step': best_step, 'production_enabled': False}))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--architecture', choices=['raw', 'contrast'], required=True)
    parser.add_argument('--objective', choices=['batch', 'patch-hard'], required=True)
    parser.add_argument('--partial-research', action='store_true')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--evaluate-every', type=int, default=100)
    parser.add_argument('--learning-rate', type=float, default=.001)
    parser.add_argument('--seed', type=int, default=42)
    train(parser.parse_args())
