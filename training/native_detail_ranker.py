"""Residual donor scoring from learned 48-pixel features without spatial decimation."""
import copy

import torch
from torch import nn
from torch.nn import functional as F

from training.focused_transport_ranker import ARCHITECTURE as PARENT_ARCHITECTURE, FocusedDonorRanker

ARCHITECTURE = "native-skin-donor-ranker-detail-48-v1"


class NativeDetailBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(9, 8, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(8, 8, 3, padding=1), nn.SiLU())
        self.score = nn.Sequential(nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def forward(self, candidates):
        support, known = candidates[:, 6:7], candidates[:, 7:8]
        inner = support * F.max_pool2d(1 - support, 3, stride=1, padding=1)
        ring = (F.max_pool2d(support, 5, stride=1, padding=2) - support) * known
        regions = torch.cat((support, inner, ring, known), dim=1).flatten(2)
        features = self.encoder(candidates).flatten(2)
        # Each region retains native pixels until after nonlinear convolutions.
        pooled = torch.bmm(regions, features.transpose(1, 2)) / regions.sum(2, keepdim=True).clamp_min(1)
        return self.score(pooled.flatten(1))


class NativeDetailRanker(FocusedDonorRanker):
    def __init__(self):
        super().__init__()
        self.detail = NativeDetailBranch()

    def forward(self, candidates):
        return super().forward(candidates) + self.detail(candidates).flatten()


def initialize(state, detail=True, device="cuda", seed=20261222):
    if state["architecture"] != PARENT_ARCHITECTURE or len(state["optimizer"]["param_groups"]) != 2:
        raise ValueError("A two-group focused donor checkpoint is required.")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = NativeDetailRanker() if detail else FocusedDonorRanker()
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    expected = [name for name in model.state_dict() if name.startswith("detail.")] if detail else []
    if missing != expected or unexpected:
        raise ValueError("Checkpoint does not match the shared ranking backbone.")
    model.to(device)
    common = list(model.encoder.parameters()) + list(model.score.parameters())
    optimizer = torch.optim.AdamW([{"params": common}, {"params": list(model.focus.parameters())}])
    optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
    if detail:
        group = optimizer.param_groups[0]
        optimizer.add_param_group({"params": list(model.detail.parameters()), "lr": group["lr"],
                                   "weight_decay": group["weight_decay"], "betas": group["betas"], "eps": group["eps"]})
    return model, optimizer


def from_state(state):
    if state["architecture"] not in (ARCHITECTURE, PARENT_ARCHITECTURE):
        raise ValueError("Unsupported native-detail experiment architecture.")
    model = NativeDetailRanker() if state["architecture"] == ARCHITECTURE else FocusedDonorRanker()
    model.load_state_dict(state["model"], strict=True)
    return model
