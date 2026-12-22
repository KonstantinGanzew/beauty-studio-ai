"""Differentiable expected reconstruction regret for full donor-candidate groups."""
import math

import torch
from torch.nn import functional as F


def expected_regret_loss(logits, costs, lengths, temperature=1.):
    """Mean over groups of sum softmax(score/T) * (detached cost - minimum cost).

    This optimizes expected cost under the predicted distribution, not the
    discontinuous argmax cost used at inference. Reference costs are labels only.
    """
    if (logits.ndim != 1 or costs.shape != logits.shape or not lengths
            or min(lengths) < 1 or sum(lengths) != logits.numel()
            or not math.isfinite(temperature) or temperature <= 0):
        raise ValueError("Aligned scores/costs, nonempty groups and a positive finite temperature are required.")
    if not torch.isfinite(logits).all() or not torch.isfinite(costs).all():
        raise ValueError("Scores and reference costs must be finite.")
    terms, start = [], 0
    for length in lengths:
        target = costs[start:start + length].detach()
        regret = target - target.min()
        predicted = F.softmax(logits[start:start + length] / temperature, 0)
        terms.append((predicted * regret).sum())
        start += length
    return torch.stack(terms).mean()
