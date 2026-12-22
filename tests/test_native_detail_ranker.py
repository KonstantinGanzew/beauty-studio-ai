import torch
from torch.nn import functional as F

from scripts.evaluate_repair_texture import equal_state
from training.focused_transport_ranker import ARCHITECTURE as PARENT_ARCHITECTURE, FocusedDonorRanker
from training.native_detail_ranker import ARCHITECTURE, NativeDetailBranch, NativeDetailRanker, from_state, initialize


def inputs():
    values = torch.rand(3, 9, 48, 48)
    values[:, 6] = 0
    values[:, 6, 16:32, 16:32] = 1
    values[:, 7] = 1 - values[:, 6]
    values[:, 8] = 1
    values[:, :3] *= values[:, 7:8]
    return values


def test_initialization_retains_parent_scores_optimizer_rng_and_can_start_learning():
    torch.manual_seed(31)
    parent = FocusedDonorRanker()
    optimizer = torch.optim.AdamW([{"params": list(parent.encoder.parameters()) + list(parent.score.parameters())},
                                  {"params": list(parent.focus.parameters())}], lr=.0003, weight_decay=.0001)
    values = inputs()
    parent(values).sum().backward()
    optimizer.step()
    state = {"architecture": PARENT_ARCHITECTURE, "model": parent.state_dict(), "optimizer": optimizer.state_dict()}
    before = torch.get_rng_state().clone()
    model, adapted_opt = initialize(state, device="cpu")
    assert torch.equal(before, torch.get_rng_state()) and torch.equal(model(values), parent(values))
    adapted = adapted_opt.state_dict()
    assert equal_state(adapted["state"], state["optimizer"]["state"])
    assert equal_state(adapted["param_groups"][:2], state["optimizer"]["param_groups"])
    assert len(adapted["param_groups"]) == 3
    model(values).sum().backward()
    assert model.detail.score[-1].weight.grad.abs().sum() > 0
    adapted_opt.step()
    adapted_opt.zero_grad(set_to_none=True)
    model(values).sum().backward()
    assert model.detail.encoder[0].weight.grad.abs().sum() > 0
    shared = next(iter(adapted_opt.state.values()))["exp_avg"]
    shared.zero_()
    assert next(iter(optimizer.state.values()))["exp_avg"].abs().sum() > 0


def test_native_branch_distinguishes_detail_that_eight_pixel_averaging_erases():
    values = torch.zeros(2, 9, 48, 48)
    yy, xx = torch.meshgrid(torch.arange(48), torch.arange(48), indexing="ij")
    values[0, 3:6] = .25 + .5 * ((xx + yy) % 2)
    values[1, 3:6] = .25 + .5 * (yy % 2)
    values[:, 6, 16:32, 16:32] = 1
    values[:, 7] = 1 - values[:, 6]
    values[:, 8] = 1
    assert torch.equal(F.avg_pool2d(values[0:1], 8), F.avg_pool2d(values[1:2], 8))
    branch = NativeDetailBranch()
    with torch.no_grad():
        for parameter in branch.parameters():
            parameter.zero_()
        branch.encoder[0].weight[0, 3, 1, 1] = 1
        branch.encoder[0].weight[0, 3, 1, 2] = -1
        branch.encoder[2].weight[0, 0, 1, 1] = 1
        branch.score[0].weight[0, 0] = 1
        branch.score[2].weight[0, 0] = 1
        scores = branch(values).flatten()
    assert scores[0] - scores[1] > .01


def test_trained_branch_roundtrip_batch_independence_and_empty_regions():
    torch.manual_seed(42)
    model = NativeDetailRanker().eval()
    with torch.no_grad():
        model.detail.score[-1].weight.fill_(.25)
    restored = from_state({"architecture": ARCHITECTURE, "model": model.state_dict()}).eval()
    values = inputs()
    values[2, 6:8] = 0
    with torch.no_grad():
        scores = model(values)
        assert torch.equal(scores, restored(values))
        singleton = torch.cat([restored(value[None]) for value in values])
    assert torch.isfinite(scores).all() and torch.allclose(scores, singleton, rtol=1e-5, atol=1e-6)
