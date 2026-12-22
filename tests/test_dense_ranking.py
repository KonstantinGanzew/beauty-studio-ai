import copy

import numpy as np
import pytest
import torch

from training.dense_ranking import initialize, sample_candidates, texture_ranking_loss
from training.focused_transport_ranker import ARCHITECTURE, FocusedDonorRanker
from training.transport_ranker import ranking_loss


def test_texture_constraint_changes_gradient_away_from_cheaper_wrong_texture():
    costs = torch.tensor([0., 10.], requires_grad=True)
    feasible = torch.tensor([False, True])
    a = torch.zeros(2, requires_grad=True)
    b = torch.zeros(2, requires_grad=True)
    texture_ranking_loss(a, costs, feasible, [2], False).backward()
    texture_ranking_loss(b, costs, feasible, [2], True).backward()
    assert a.grad[0] < 0 and b.grad[0] > 0 and b.grad[1] < 0
    assert costs.grad is None


def test_all_or_no_feasible_candidates_reduce_to_original_group_loss():
    logits = torch.tensor([.1, .2, -.5, .8, .4], requires_grad=True)
    costs = torch.tensor([2., 4., 1., 5., 8.])
    expected = ranking_loss(logits, costs, [2, 3])
    for mask in (torch.ones(5, dtype=torch.bool), torch.zeros(5, dtype=torch.bool), torch.tensor([True, True, False, False, False])):
        actual = texture_ranking_loss(logits, costs, mask, [2, 3], True)
        assert torch.equal(actual, expected)
    with pytest.raises(ValueError):
        texture_ranking_loss(logits, costs, torch.ones(5), [2, 3], True)


def test_sampling_is_matched_unique_and_includes_both_training_targets():
    costs = np.arange(100, dtype=np.float32)
    feasible = np.zeros(100, bool)
    feasible[80:] = True
    a, b = np.random.default_rng(42), np.random.default_rng(42)
    seen = set()
    for _ in range(20):
        first, second = sample_candidates(costs, feasible, a), sample_candidates(costs, feasible, b)
        assert np.array_equal(first, second) and len(first) == len(set(first)) == 32
        assert 0 in first and 80 in first
        seen.update(first.tolist())
    assert len(seen) > 90
    assert np.array_equal(sample_candidates(costs[:10], feasible[:10], a), np.arange(10))
    with pytest.raises(ValueError):
        sample_candidates(costs, feasible, a, limit=1)


def test_initialization_preserves_all_weights_and_optimizer_groups_without_aliasing():
    model = FocusedDonorRanker()
    common = list(model.encoder.parameters()) + list(model.score.parameters())
    optimizer = torch.optim.AdamW([{'params': common}, {'params': list(model.focus.parameters())}], lr=.0003)
    for param in model.parameters():
        param.grad = torch.ones_like(param)
    optimizer.step()
    state = {'architecture': ARCHITECTURE, 'model': copy.deepcopy(model.state_dict()), 'optimizer': copy.deepcopy(optimizer.state_dict())}
    a, opt_a = initialize(state, 'cpu')
    b, opt_b = initialize(state, 'cpu')
    assert all(torch.equal(value, a.state_dict()[key]) for key, value in state['model'].items())
    assert opt_a.state_dict()['param_groups'] == opt_b.state_dict()['param_groups'] == state['optimizer']['param_groups']
    for param, values in opt_a.state_dict()['state'].items():
        assert all(torch.equal(v, state['optimizer']['state'][param][k]) for k, v in values.items())
    with torch.no_grad():
        next(a.parameters()).add_(1)
    assert torch.equal(next(b.parameters()), next(model.parameters()))
