import pytest
import torch

from training.risk_ranking import expected_regret_loss


def test_gradient_matches_expected_cost_and_reference_has_no_gradient():
    logits = torch.tensor([.4, -.1, .2], dtype=torch.float64, requires_grad=True)
    costs = torch.tensor([3., 1., 2.], dtype=torch.float64, requires_grad=True)
    temperature = .75
    loss = expected_regret_loss(logits, costs, [3], temperature)
    loss.backward()
    probability = torch.softmax(logits.detach() / temperature, 0)
    regret = costs.detach() - costs.detach().min()
    expected = probability * (regret - probability @ regret) / temperature
    assert torch.allclose(logits.grad, expected, atol=1e-14, rtol=0)
    assert costs.grad is None and logits.grad[1] < 0 and logits.grad[0] > 0
    assert torch.autograd.gradcheck(lambda values: expected_regret_loss(values, costs, [3], temperature), (logits,))


def test_cost_and_logit_offsets_do_not_change_loss_and_groups_have_equal_weight():
    logits = torch.zeros(5, dtype=torch.float64, requires_grad=True)
    costs = torch.tensor([0., 2., 3., 3., 3.], dtype=torch.float64)
    assert expected_regret_loss(logits, costs, [2, 3]).item() == .5
    shifted_scores = logits + torch.tensor([50., 50., -70., -70., -70.])
    shifted_costs = costs + torch.tensor([10., 10., 100., 100., 100.])
    assert torch.equal(expected_regret_loss(logits, costs, [2, 3]), expected_regret_loss(shifted_scores, shifted_costs, [2, 3]))
    zero = expected_regret_loss(logits, torch.ones_like(costs), [2, 3])
    zero.backward()
    assert zero.item() == 0 and torch.equal(logits.grad, torch.zeros_like(logits))


def test_extreme_scores_stay_finite_and_invalid_contract_is_rejected():
    logits = torch.tensor([10000., -10000.])
    costs = torch.tensor([4., 0.])
    assert expected_regret_loss(logits, costs, [2]).item() == 4
    assert expected_regret_loss(logits.flip(0), costs, [2]).item() == 0
    for lengths, temperature in (([], 1.), ([1], 1.), ([0, 2], 1.), ([2], 0.), ([2], float('inf'))):
        with pytest.raises(ValueError):
            expected_regret_loss(logits, costs, lengths, temperature)
    with pytest.raises(ValueError):
        expected_regret_loss(torch.tensor([float('nan'), 0.]), costs, [2])
