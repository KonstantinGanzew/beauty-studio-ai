"""Convergence diagnosis of a 68-parameter head, without changing frozen features."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from beautystudio.model_store import ROOT, digest
from .blemish_candidate import load_detector
from .partial_skin import load
from .skin_transfer import capture_input, frozen_digest, normalized, standardize, to_standardized, from_standardized
from .train_partial_skin import balanced_loss, metrics, pilot_gates


def run(plan_path, output, *, partial_research=False, allow_drafts=False, device='auto'):
    if not partial_research:
        raise ValueError('Explicit --partial-research required.')
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    if plan['protocol'] != 'scin-linear-convergence-v1' or plan['threshold'] != .5:
        raise ValueError('Unsupported convergence protocol.')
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
    before = frozen_digest(model)
    x, y = {key: [] for key in ('train', 'validation')}, {key: [] for key in ('train', 'validation')}
    for row, rgb, labels in samples:
        if rgb.shape != (384, 384, 3):
            raise ValueError('Expected native 384px crops.')
        feature, logits = capture_input(model, normalized(rgb, device), 'dc_images_1')
        known = torch.from_numpy(labels != 255).to(device)
        x[row['split']].append(feature[0].permute(1, 2, 0)[known].cpu().double())
        y[row['split']].append(torch.from_numpy(labels[labels != 255].copy()))
        np.save(output/(row['id']+'-baseline.npy'), logits.sigmoid().squeeze().cpu().numpy())
    x, y = {k: torch.cat(v) for k, v in x.items()}, {k: torch.cat(v) for k, v in y.items()}
    mean, scale = standardize(x['train'])
    native_w = model.dc_images_1.weight.detach().cpu().double().ravel()
    native_b = model.dc_images_1.bias.detach().cpu().double().ravel()[0]
    initial_w, initial_b = to_standardized(native_w, native_b, mean, scale)
    z = {k: (v-mean)/scale for k, v in x.items()}
    initial_difference = max(float(torch.abs(F.linear(z[k], initial_w[None], initial_b[None]).ravel()
                                             -F.linear(x[k], native_w[None], native_b[None]).ravel()).max()) for k in x)
    if initial_difference > 1e-9:
        raise ValueError('Standardization changed the initial classifier.')
    weight, bias = torch.nn.Parameter(initial_w.clone()), torch.nn.Parameter(initial_b.clone())
    optimizer = torch.optim.LBFGS([weight, bias], lr=1., max_iter=plan['iterations_per_step'],
                                  history_size=100, tolerance_grad=1e-10, tolerance_change=1e-12,
                                  line_search_fn='strong_wolfe')
    evaluations = 0

    def objective():
        logits = F.linear(z['train'], weight[None], bias[None]).ravel()
        return balanced_loss(logits, y['train'])+.5*plan['ridge']*weight.square().mean()

    def closure():
        nonlocal evaluations
        optimizer.zero_grad(set_to_none=True)
        loss = objective()
        loss.backward()
        evaluations += 1
        return loss

    history, best, best_outer, best_loss = [], None, 0, float('inf')
    for outer in range(plan['outer_steps']+1):
        if outer:
            optimizer.step(closure)
        optimizer.zero_grad(set_to_none=True)
        loss = objective()
        loss.backward()
        gradient = max(float(weight.grad.abs().max()), float(bias.grad.abs()))
        record = {'outer_step': outer, 'closure_evaluations': evaluations,
                  'regularized_training_objective': float(loss.detach()), 'gradient_inf_norm': gradient}
        with torch.no_grad():
            for split in z:
                logits = F.linear(z[split], weight[None], bias[None]).ravel()
                record[split] = {'balanced_bce': float(balanced_loss(logits, y[split])),
                                 **metrics(logits.sigmoid().numpy(), y[split].numpy())}
        if not np.isfinite(record['validation']['balanced_bce']):
            raise ValueError('Non-finite objective.')
        history.append(record)
        if record['validation']['balanced_bce'] < best_loss:
            best_loss, best_outer = record['validation']['balanced_bce'], outer
            best = (weight.detach().clone(), bias.detach().clone())
        (output/'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
        print(json.dumps(record), flush=True)
        if gradient <= plan['gradient_stop']:
            break
    selected_w, selected_b = from_standardized(*best, mean, scale)
    with torch.no_grad():
        model.dc_images_1.weight.copy_(selected_w.reshape_as(model.dc_images_1.weight).float().to(device))
        model.dc_images_1.bias.copy_(selected_b.reshape_as(model.dc_images_1.bias).float().to(device))
    rows = []
    for row, rgb, labels in samples:
        with torch.no_grad():
            probability = model(normalized(rgb, device)).sigmoid().squeeze().cpu().numpy()
        np.save(output/(row['id']+'-selected.npy'), probability)
        baseline = np.load(output/(row['id']+'-baseline.npy'), allow_pickle=False)
        rows.append({'id': row['id'], 'split': row['split'], 'baseline': metrics(baseline, labels),
                     'selected': metrics(probability, labels)})
    after = frozen_digest(model)
    if before != after:
        raise ValueError('Frozen backbone changed.')
    limits = json.loads((ROOT/'data/examples/scin-partial-training-plan-v1.json').read_text(encoding='utf-8'))['gates']
    selected = history[best_outer]['validation']
    gates = pilot_gates(history[0]['validation'], selected,
                        [row['selected'] for row in rows if row['split'] == 'validation'], limits)
    torch.save({'head': {k: v.detach().cpu() for k, v in model.dc_images_1.state_dict().items()},
                'plan_sha256': digest(plan_path), 'selected_outer': best_outer}, output/'selected-head.pt')
    report = {'protocol': plan['protocol'], 'plan': plan, 'plan_sha256': digest(plan_path),
              'manifest_sha256': digest(manifest_path), 'device_features': device, 'device_optimizer': 'cpu-float64',
              'trainable_parameters': 68, 'initial_reparameterization_max_logit_error': initial_difference,
              'history': history, 'selected_outer': best_outer, 'selected': history[best_outer],
              'converged': history[-1]['gradient_inf_norm'] <= plan['gradient_stop'],
              'backbone_before_sha256': before, 'backbone_after_sha256': after,
              'rows': rows, 'pilot_gates': gates, 'pilot_passed': all(gates.values()),
              'expert_verified': False, 'independent_test': False, 'production_enabled': False,
              'reserved_test_pixels_read_in_this_pilot': False, 'allow_drafts': allow_drafts,
              'code_sha256': {name: digest(ROOT/name) for name in ('training/skin_transfer.py', 'training/skin_linear_audit.py', 'training/partial_skin.py', 'training/train_partial_skin.py')},
              'seconds': time.monotonic()-started,
              'files_sha256': {p.name: digest(p) for p in output.iterdir() if p.is_file()}}
    (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'converged': report['converged'], 'selected_outer': best_outer, 'gates': gates, 'seconds': report['seconds']}))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--partial-research', action='store_true')
    parser.add_argument('--allow-drafts', action='store_true')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()
    run(args.plan, args.output, partial_research=args.partial_research, allow_drafts=args.allow_drafts, device=args.device)
