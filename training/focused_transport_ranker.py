"""Donor scoring with separate learned features for the insertion and its observed ring."""
import copy

import torch
from torch import nn
from torch.nn import functional as F

from training.transport_ranker import ARCHITECTURE as PARENT_ARCHITECTURE, DonorRanker

ARCHITECTURE = "native-skin-donor-ranker-focused-48-v1"


def weighted_features(features, support):
    weights = F.avg_pool2d(support, 8)
    total = weights.sum((2, 3)).clamp_min(1e-8)
    return (features * weights).sum((2, 3)) / total


class FocusedDonorRanker(DonorRanker):
    def __init__(self):
        super().__init__()
        self.focus = nn.Linear(128, 1, bias=False)
        nn.init.zeros_(self.focus.weight)

    def forward(self, candidates):
        features = self.encoder(candidates)
        global_score = self.score(features.mean((2, 3)))
        support = candidates[:, 6:7]
        ring = (F.max_pool2d(support, 5, stride=1, padding=2) - support) * candidates[:, 7:8]
        local = torch.cat((weighted_features(features, support), weighted_features(features, ring)), 1)
        return (global_score + self.focus(local)).flatten()


def initialize(state, focused, lr, weight_decay, device):
    if state["architecture"] != PARENT_ARCHITECTURE:
        raise ValueError("Expected the original donor ranker checkpoint.")
    model = FocusedDonorRanker() if focused else DonorRanker()
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    if unexpected or missing != (["focus.weight"] if focused else []):
        raise ValueError("Parent checkpoint does not match the shared ranking backbone.")
    model.to(device)
    common = list(model.encoder.parameters()) + list(model.score.parameters())
    optimizer = torch.optim.AdamW(common, lr=lr, weight_decay=weight_decay)
    optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
    if focused:
        optimizer.add_param_group({"params": list(model.focus.parameters()), "lr": lr, "weight_decay": weight_decay})
    return model, optimizer
