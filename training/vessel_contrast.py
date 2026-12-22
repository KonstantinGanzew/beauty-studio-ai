"""Local contrast features and per-crop partial supervision for vessel research."""
import math

import torch
from torch import nn
from torch.nn import functional as F

ARCHITECTURE = 'partial-vessel-contrast-cnn-v2'


def contrast_features(image):
    # These are analysis features, never a processed RGB photograph. Raw RGB is
    # retained so the learned network can distinguish similarly textured areas.
    channels = [image]
    for window in (3, 7, 15):
        mean = F.avg_pool2d(image, window, stride=1, padding=window // 2, count_include_pad=False)
        channels.append((image - mean) * 4.)
    return torch.cat(channels, dim=1)


class ContrastVesselNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(12, 24, 3, padding=1)
        self.blocks = nn.ModuleList(nn.Conv2d(24, 24, 3, padding=d, dilation=d) for d in (1, 2, 4, 8))
        self.head = nn.Sequential(nn.Conv2d(24, 8, 3, padding=1), nn.LeakyReLU(.1), nn.Conv2d(8, 1, 1))
        nn.init.constant_(self.head[-1].bias, -2.)

    def forward(self, image):
        value = F.leaky_relu(self.stem(contrast_features(image)), .1)
        for layer in self.blocks:
            value = F.leaky_relu(value + .2 * layer(value), .1)
        return self.head(value)


def patch_hard_loss(logits, labels, fraction=.25):
    """Equal observed classes per crop; hardest quarter of explicit negatives.

    Unknown pixels are never mined. Equal crop contribution prevents a large iris
    polygon in one image from drowning out small retained sclera patches elsewhere.
    """
    if logits.ndim != 4 or logits.shape[1] != 1 or labels.shape != logits.shape[:1] + logits.shape[2:]:
        raise ValueError('Partial loss tensor shape mismatch.')
    if not 0 < fraction <= 1 or not torch.all((labels == 0) | (labels == 1) | (labels == 255)):
        raise ValueError('Invalid mining fraction or partial-label code.')
    crop_losses = []
    for values, target in zip(logits[:, 0], labels, strict=True):
        terms = []
        if (target == 1).any():
            terms.append(F.softplus(-values[target == 1]).mean())
        if (target == 0).any():
            losses = F.softplus(values[target == 0])
            terms.append(losses.topk(max(1, math.ceil(losses.numel() * fraction))).values.mean())
        if terms:
            crop_losses.append(torch.stack(terms).mean())
    if not crop_losses:
        raise ValueError('An unlabelled batch cannot supply a training loss.')
    return torch.stack(crop_losses).mean()
