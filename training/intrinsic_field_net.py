"""Small learned exposure decoder; frozen intrinsic networks are not trained here."""
import torch
from torch import nn
from torch.nn import functional as F

from .intrinsic_features import CHANNELS, LIMIT


def block(inputs, outputs):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1), nn.GroupNorm(4, outputs), nn.SiLU(),
                         nn.Conv2d(outputs, outputs, 3, padding=1), nn.GroupNorm(4, outputs), nn.SiLU())


class IntrinsicFieldNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = block(CHANNELS, 16)
        self.second = block(16, 32)
        self.third = block(32, 64)
        self.up_second = block(96, 32)
        self.up_first = block(48, 16)
        self.head = nn.Conv2d(16+CHANNELS, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, inputs):
        first = self.first(inputs)
        second = self.second(F.avg_pool2d(first, 2))
        third = self.third(F.avg_pool2d(second, 2))
        up = self.up_second(torch.cat((F.interpolate(third, size=second.shape[-2:], mode='bilinear', align_corners=False), second), 1))
        up = self.up_first(torch.cat((F.interpolate(up, size=first.shape[-2:], mode='bilinear', align_corners=False), first), 1))
        return torch.tanh(self.head(torch.cat((up, inputs), 1))) * LIMIT


def field_loss(prediction, target, weight):
    error = ((prediction-target)/LIMIT).square()
    changed = target.abs() > .005
    sums, counts = [], []
    for region in (changed, ~changed):
        weights = weight*region
        count = weights.sum((1, 2, 3))
        sums.append((error*weights).sum((1, 2, 3))/count.clamp_min(1e-8))
        counts.append((count > 0).float())
    fidelity = ((sums[0]+sums[1])/(counts[0]+counts[1]).clamp_min(1)).mean()
    variation = ((prediction[..., 1:, :]-prediction[..., :-1, :]).abs().mean()
                 + (prediction[..., :, 1:]-prediction[..., :, :-1]).abs().mean())/LIMIT
    return fidelity + .001*variation
