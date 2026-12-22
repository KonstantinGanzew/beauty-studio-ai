"""Train a research vessel detector using explicit partial, non-expert annotations."""
import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from beautystudio.model_store import digest
from .vessel_annotations import load_patches
from .vessel_network import ARCHITECTURE, VesselNet, padded_tensor, partial_loss, training_crop


def counts(probabilities, labels, threshold):
    selected = probabilities >= threshold
    return {'tp': int((selected & (labels == 1)).sum()), 'fp': int((selected & (labels == 0)).sum()),
            'fn': int((~selected & (labels == 1)).sum()), 'tn': int((~selected & (labels == 0)).sum()),
            'selected_unknown': int((selected & (labels == 255)).sum()), 'unknown': int((labels == 255).sum())}


def metrics(rows):
    result = {key: sum(row[key] for row in rows) for key in ('tp', 'fp', 'fn', 'tn', 'selected_unknown', 'unknown')}
    tp, fp, fn, tn = (result[key] for key in ('tp', 'fp', 'fn', 'tn'))
    result.update({'precision_on_labelled_pixels': tp / max(1, tp + fp),
                   'recall_on_labelled_pixels': tp / max(1, tp + fn),
                   'f1_on_labelled_pixels': 2 * tp / max(1, 2 * tp + fp + fn),
                   'retained_pixel_false_positive_rate': fp / max(1, fp + tn)})
    return result


def evaluate(model, patches, device):
    model.eval()
    loss_terms, rows = [], []
    with torch.inference_mode():
        for patch in patches:
            height, width = patch.labels.shape
            logits = model(torch.from_numpy(padded_tensor(patch.rgb)).to(device))[:, :, :height, :width]
            loss_terms.append(float(partial_loss(logits, torch.from_numpy(patch.labels[None]).to(device))))
            probability = logits.sigmoid().cpu().numpy()[0, 0]
            rows.append({'id': patch.identifier, 'thresholds': {str(t): counts(probability, patch.labels, t) for t in (.5, .9, .95)}})
    return {'mean_patch_partial_loss': float(np.mean(loss_terms)),
            'thresholds': {str(t): metrics([row['thresholds'][str(t)] for row in rows]) for t in (.5, .9, .95)},
            'per_patch': rows}


def train(args):
    if not args.partial_research:
        raise ValueError('Explicit --partial-research is required: labels are sparse and not expert-verified.')
    if args.steps < 1 or args.batch < 1 or args.batch > 32 or args.evaluate_every < 1 or not 0 < args.learning_rate <= .01:
        raise ValueError('Invalid research training parameters.')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable.')
    device = torch.device(args.device)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    generator = np.random.default_rng(args.seed)
    patches = load_patches(args.manifest, args.annotations)
    train_patches = [p for p in patches if p.split == 'train']
    val_patches = [p for p in patches if p.split == 'val']
    for split in (train_patches, val_patches):
        if not any((p.labels == 1).any() for p in split) or not any((p.labels == 0).any() for p in split):
            raise ValueError('Both observed classes are required in each split.')
    if any(min(p.labels.shape) < 128 or max(p.labels.shape) > 256 for p in patches):
        raise ValueError('This pilot requires native crops between 128 and 256 pixels per side.')
    args.output.mkdir(parents=True, exist_ok=False)
    sources = ('training/vessel_network.py', 'training/vessel_annotations.py', 'training/train_vessels.py')
    source_hashes = {name: digest(Path(name)) for name in sources}
    for name in sources:
        target = args.output / 'source-snapshot' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(name, target)
    shutil.copyfile(args.manifest, args.output / 'source-manifest.json')
    shutil.copyfile(args.annotations, args.output / 'partial-annotations.json')
    model = VesselNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    configuration = {'architecture': ARCHITECTURE, 'manifest_sha256': digest(args.manifest),
                     'annotation_sha256': digest(args.annotations), 'seed': args.seed, 'batch': args.batch,
                     'learning_rate': args.learning_rate, 'tile': 128, 'device': str(device),
                     'parameters': sum(p.numel() for p in model.parameters()), 'source_hashes_at_run': source_hashes,
                     'training_sources': sorted({p.source_id for p in train_patches}),
                     'validation_sources': sorted({p.source_id for p in val_patches}),
                     'expert_verified': False, 'subject_disjointness_verified': False, 'production_enabled': False}
    (args.output / 'configuration.json').write_text(json.dumps(configuration, indent=2), encoding='utf-8')
    history = [{'step': 0, 'validation': evaluate(model, val_patches, device)}]
    best_loss, best_step, start = history[0]['validation']['mean_patch_partial_loss'], 0, time.perf_counter()
    torch.save({'configuration': configuration, 'step': 0, 'model': model.state_dict(),
                'validation': history[0]['validation']}, args.output / 'best.pt')
    for step in range(1, args.steps + 1):
        model.train()
        chosen = [train_patches[int(generator.integers(len(train_patches)))] for _ in range(args.batch)]
        samples = [training_crop(patch, generator) for patch in chosen]
        image = torch.from_numpy(np.stack([sample[0] for sample in samples])).to(device)
        labels = torch.from_numpy(np.stack([sample[1] for sample in samples])).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = partial_loss(model(image), labels)
        if not torch.isfinite(loss):
            raise ValueError('Non-finite research training loss; previous checkpoints retained.')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        if step % args.evaluate_every == 0 or step == args.steps:
            validation = evaluate(model, val_patches, device)
            history.append({'step': step, 'training_batch_loss': float(loss.detach()), 'validation': validation,
                            'elapsed_seconds': time.perf_counter() - start})
            checkpoint = {'configuration': configuration, 'step': step, 'model': model.state_dict(),
                          'optimizer': optimizer.state_dict(), 'numpy_generator_state': generator.bit_generator.state,
                          'torch_rng_state': torch.get_rng_state(), 'validation': validation}
            torch.save(checkpoint, args.output / 'last.pt')
            if validation['mean_patch_partial_loss'] < best_loss:
                best_loss, best_step = validation['mean_patch_partial_loss'], step
                torch.save(checkpoint, args.output / 'best.pt')
            (args.output / 'history.json').write_text(json.dumps(history, indent=2, allow_nan=False), encoding='utf-8')
            print(json.dumps({'step': step, 'validation_loss': validation['mean_patch_partial_loss'],
                              'validation_partial_f1_05': validation['thresholds']['0.5']['f1_on_labelled_pixels'],
                              'best_step': best_step}), flush=True)
    if source_hashes != {name: digest(Path(name)) for name in sources}:
        raise ValueError('Training sources changed during the experiment.')
    best = torch.load(args.output / 'best.pt', map_location=device, weights_only=True)
    model.load_state_dict(best['model'], strict=True)
    report = {'protocol': 'partial-vessel-training-pilot-v1', **configuration, 'steps_completed': args.steps,
              'best_step': best_step, 'training': evaluate(model, train_patches, device),
              'validation': evaluate(model, val_patches, device), 'training_performed': True,
              'reserved_source_loaded': False, 'independent_test_performed': False,
              'professional_quality_evaluated': False, 'rgb_processing_performed': False,
              'limitations': 'Sparse assistant labels on three training sources and one validation source. '
              'Unlabelled pixels have no ground truth. These metrics do not estimate full-image precision or real retouch quality.'}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'completed': True, 'best_step': best_step, 'production_enabled': False}))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--partial-research', action='store_true')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--evaluate-every', type=int, default=100)
    parser.add_argument('--learning-rate', type=float, default=.001)
    parser.add_argument('--seed', type=int, default=42)
    train(parser.parse_args())
