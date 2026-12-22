import numpy as np
import pytest
import torch

from scripts.evaluate_repair_texture import equal_state
from training.context_transport_ranker import ContextDonorRanker, initialize
from training.focused_transport_ranker import ARCHITECTURE, FocusedDonorRanker
from training.transport_batching import batched_scores


def test_context_initialization_preserves_scores_optimizer_and_rng():
    torch.manual_seed(31)
    parent = FocusedDonorRanker()
    optimizer = torch.optim.AdamW([{"params": list(parent.encoder.parameters()) + list(parent.score.parameters())},
                                  {"params": list(parent.focus.parameters())}], lr=.0003, weight_decay=.0001)
    inputs = torch.rand(3, 9, 48, 48)
    inputs[:, 6:9] = (inputs[:, 6:9] > .5).float()
    parent(inputs).sum().backward()
    optimizer.step()
    state = {"architecture": ARCHITECTURE, "model": parent.state_dict(), "optimizer": optimizer.state_dict()}
    before = torch.get_rng_state().clone()
    control, control_opt = initialize(state, False, "cpu")
    model, adapted_opt = initialize(state, True, "cpu")
    assert torch.equal(before, torch.get_rng_state())
    assert torch.equal(model(inputs), parent(inputs)) and torch.equal(control(inputs), parent(inputs))
    assert equal_state(control_opt.state_dict(), state["optimizer"])
    adapted = adapted_opt.state_dict()
    assert equal_state(adapted["state"], state["optimizer"]["state"])
    assert equal_state(adapted["param_groups"][:2], state["optimizer"]["param_groups"])
    assert len(adapted["param_groups"]) == 3
    assert sum(p.numel() for p in model.parameters()) == 33186
    model(inputs).sum().backward()
    assert model.context[-1].weight.grad.abs().sum() > 0
    assert model.context[0].weight.grad.abs().sum() == 0
    shared = next(iter(adapted_opt.state.values()))["exp_avg"]
    shared.zero_()
    assert next(iter(optimizer.state.values()))["exp_avg"].abs().sum() > 0


def test_context_can_express_joint_inside_ring_interaction():
    model = ContextDonorRanker()
    with torch.no_grad():
        for parameter in model.context.parameters():
            parameter.zero_()
        model.context[0].weight[0, 0] = 1
        model.context[0].weight[0, 64] = 1
        model.context[-1].weight[0, 0] = 1
    features = torch.zeros(4, 128)
    features[:, 0] = torch.tensor([0., 1., 0., 1.])
    features[:, 64] = torch.tensor([0., 0., 1., 1.])
    scores = model.context(features).flatten()
    assert abs(float((scores[3] - scores[2] - scores[1] + scores[0]).detach())) > .2


def test_batching_keeps_group_choices_and_skips_training_inputs():
    data = np.arange(15, dtype=np.uint8).reshape(15, 1)
    manifest = {"groups": [{"start": 8, "count": 4, "split": "val"},
                            {"start": 0, "count": 8, "split": "train"},
                            {"start": 12, "count": 3, "split": "val"}]}
    seen = []
    def predict(values):
        seen.append(values[:, 0].tolist())
        return values[:, 0].astype(np.float32)
    choices, scores = batched_scores(predict, manifest, data, 5)
    assert choices == {0: 3, 2: 2} and scores == {0: [8., 9., 10., 11.], 2: [12., 13., 14.]}
    assert seen == [[8, 9, 10, 11, 12], [13, 14]]
    assert batched_scores(predict, {"groups": []}, data) == ({}, {})
    with pytest.raises(ValueError):
        batched_scores(predict, manifest, data, 0)
    with pytest.raises(ValueError):
        batched_scores(lambda _: np.array([np.nan]), manifest, data, 1)
    with pytest.raises(ValueError):
        batched_scores(lambda values: np.zeros((len(values), 1)), manifest, data)
