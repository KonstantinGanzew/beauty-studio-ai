"""Matched donor sampling and texture-constrained supervision; hidden labels are training-only."""
import copy

import numpy as np
import torch
from torch.nn import functional as F

from training.focused_transport_ranker import ARCHITECTURE, FocusedDonorRanker
from training.transport_ranker import ranking_loss


def sample_candidates(costs, feasible, rng, limit=32):
    if (costs.ndim != 1 or feasible.shape != costs.shape or feasible.dtype != bool
            or not len(costs) or not np.isfinite(costs).all() or limit < 2):
        raise ValueError("Finite costs, aligned boolean feasibility and a candidate limit >=2 are required.")
    if len(costs) <= limit:
        return np.arange(len(costs))
    forced = {int(costs.argmin())}
    possible = np.flatnonzero(feasible)
    if len(possible):
        forced.add(int(possible[np.argmin(costs[possible])]))
    remaining = np.asarray([i for i in range(len(costs)) if i not in forced])
    sampled = rng.choice(remaining, limit - len(forced), replace=False)
    return np.asarray(sorted(forced | set(sampled.tolist())), dtype=np.int64)


def texture_ranking_loss(logits, costs, feasible, lengths, constrained, temperature=1.):
    if not constrained:
        return ranking_loss(logits, costs, lengths, temperature)
    if (logits.ndim != 1 or costs.shape != logits.shape or feasible.shape != logits.shape
            or feasible.dtype != torch.bool or not lengths or min(lengths) < 1
            or sum(lengths) != logits.numel() or temperature <= 0):
        raise ValueError("Aligned scores, costs, boolean feasibility and nonempty groups are required.")
    terms, start = [], 0
    for length in lengths:
        predicted, target = logits[start:start + length], costs[start:start + length]
        eligible = feasible[start:start + length]
        weight = -target.detach() / temperature
        if eligible.any():
            weight = weight.masked_fill(~eligible, float('-inf'))
        distribution = F.softmax(weight, 0)
        terms.append(-(distribution * F.log_softmax(predicted, 0)).sum())
        start += length
    return torch.stack(terms).mean()


def initialize(state, device='cuda'):
    if state['architecture'] != ARCHITECTURE or len(state['optimizer']['param_groups']) != 2:
        raise ValueError("Expected the two-group focused checkpoint from 0.42.")
    model = FocusedDonorRanker().to(device)
    model.load_state_dict(state['model'], strict=True)
    common = list(model.encoder.parameters()) + list(model.score.parameters())
    optimizer = torch.optim.AdamW([{'params': common}, {'params': list(model.focus.parameters())}])
    optimizer.load_state_dict(copy.deepcopy(state['optimizer']))
    return model, optimizer
