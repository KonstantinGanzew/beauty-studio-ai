import copy

import pytest
import torch

from training.focused_transport_ranker import FocusedDonorRanker, initialize, weighted_features
from training.transport_ranker import ARCHITECTURE, DonorRanker, ranking_loss


def sample_inputs():
    torch.manual_seed(38)
    inputs = torch.rand(3, 9, 48, 48)
    inputs[:, 6] = 0
    inputs[:, 6, 20:28, 20:28] = 1
    inputs[:, 7] = 1 - inputs[:, 6]
    inputs[:, 8] = 1
    return inputs


def test_zero_focus_preserves_parent_scores_and_receives_learning_gradient():
    inputs = sample_inputs()
    parent = DonorRanker()
    model = FocusedDonorRanker()
    model.load_state_dict(parent.state_dict(), strict=False)
    assert torch.equal(parent(inputs), model(inputs))
    loss = ranking_loss(model(inputs), torch.tensor([0., 2., 4.]), [3])
    loss.backward()
    assert torch.isfinite(model.focus.weight.grad).all() and model.focus.weight.grad.abs().max() > 0


def test_weighted_features_use_only_selected_cells_and_empty_support_is_finite():
    features = torch.full((1, 2, 6, 6), 100.)
    features[:, :, 2, 3] = torch.tensor([7., 9.])
    support = torch.zeros(1, 1, 48, 48)
    support[:, :, 16:24, 24:32] = 1
    assert torch.equal(weighted_features(features, support), torch.tensor([[7., 9.]]))
    assert torch.equal(weighted_features(features, torch.zeros_like(support)), torch.zeros(1, 2))


def test_shared_optimizer_moments_and_first_update_are_preserved():
    inputs = sample_inputs()
    parent = DonorRanker()
    optimizer = torch.optim.AdamW(parent.parameters(), lr=.0003, weight_decay=.0001)
    ranking_loss(parent(inputs), torch.tensor([0., 2., 4.]), [3]).backward()
    optimizer.step()
    state = {"architecture": ARCHITECTURE, "model": copy.deepcopy(parent.state_dict()), "optimizer": copy.deepcopy(optimizer.state_dict())}
    baseline, a = initialize(state, False, .0003, .0001, "cpu")
    focused, b = initialize(state, True, .0003, .0001, "cpu")
    assert torch.equal(baseline(inputs), focused(inputs))
    for model, current in ((baseline, a), (focused, b)):
        current.zero_grad(set_to_none=True)
        ranking_loss(model(inputs), torch.tensor([4., 1., 0.]), [3]).backward()
        current.step()
    for name, value in baseline.state_dict().items():
        assert torch.allclose(value, focused.state_dict()[name], atol=1e-7, rtol=0)
    assert focused.focus.weight.abs().max() > 0
    assert all(torch.equal(a.state_dict()["state"][i]["step"], b.state_dict()["state"][i]["step"]) for i in a.state_dict()["state"])
    with pytest.raises(ValueError):
        initialize({**state, "architecture": "unexpected"}, True, .0003, .0001, "cpu")
