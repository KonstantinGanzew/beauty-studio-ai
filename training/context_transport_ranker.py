"""Nonlinear joint comparison of the donor interior and observed surrounding skin."""
import copy

import torch
from torch import nn
from torch.nn import functional as F

from training.focused_transport_ranker import ARCHITECTURE as PARENT_ARCHITECTURE
from training.focused_transport_ranker import FocusedDonorRanker, weighted_features

ARCHITECTURE = "native-skin-donor-ranker-context-48-v1"


class ContextDonorRanker(FocusedDonorRanker):
    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.context[-1].weight)
        nn.init.zeros_(self.context[-1].bias)

    def forward(self, candidates):
        features = self.encoder(candidates)
        global_score = self.score(features.mean((2, 3)))
        support = candidates[:, 6:7]
        ring = (F.max_pool2d(support, 5, stride=1, padding=2) - support) * candidates[:, 7:8]
        local = torch.cat((weighted_features(features, support), weighted_features(features, ring)), 1)
        return (global_score + self.focus(local) + self.context(local)).flatten()


def initialize(state, context, device="cuda", seed=20261222):
    if state["architecture"] != PARENT_ARCHITECTURE or len(state["optimizer"]["param_groups"]) != 2:
        raise ValueError("A two-group focused donor checkpoint is required.")
    # Reproducible new branch, without changing the caller's CPU/GPU RNG states.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = ContextDonorRanker() if context else FocusedDonorRanker()
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    expected = ["context.0.weight", "context.0.bias", "context.2.weight", "context.2.bias"] if context else []
    if missing != expected or unexpected:
        raise ValueError("Checkpoint does not match the shared ranking backbone.")
    model.to(device)
    common = list(model.encoder.parameters()) + list(model.score.parameters())
    optimizer = torch.optim.AdamW([{"params": common}, {"params": list(model.focus.parameters())}])
    optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
    if context:
        group = optimizer.param_groups[0]
        optimizer.add_param_group({"params": list(model.context.parameters()), "lr": group["lr"],
                                   "weight_decay": group["weight_decay"], "betas": group["betas"], "eps": group["eps"]})
    return model, optimizer


def from_state(state):
    if state["architecture"] not in (ARCHITECTURE, PARENT_ARCHITECTURE):
        raise ValueError("Unsupported context experiment architecture.")
    model = ContextDonorRanker() if state["architecture"] == ARCHITECTURE else FocusedDonorRanker()
    model.load_state_dict(state["model"], strict=True)
    return model
