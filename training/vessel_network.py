"""Small native-resolution CNN for partial vessel research, not a medical model."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ARCHITECTURE = 'partial-vessel-dilated-cnn-v1'


class VesselNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, 3, padding=1)
        self.blocks = nn.ModuleList(nn.Conv2d(16, 16, 3, padding=d, dilation=d) for d in (1, 2, 4, 8))
        self.head = nn.Sequential(nn.Conv2d(16, 8, 3, padding=1), nn.LeakyReLU(.1), nn.Conv2d(8, 1, 1))
        nn.init.constant_(self.head[-1].bias, -2.)

    def forward(self, image):
        value = F.leaky_relu(self.stem(image), .1)
        for layer in self.blocks:
            value = F.leaky_relu(value + .2 * layer(value), .1)
        return self.head(value)


def partial_loss(logits, labels):
    """Equal class weighting within observed pixels; label 255 contributes no gradient."""
    if logits.ndim != 4 or logits.shape[1] != 1 or labels.shape != logits.shape[:1] + logits.shape[2:]:
        raise ValueError('Partial loss tensor shape mismatch.')
    if not torch.all((labels == 0) | (labels == 1) | (labels == 255)):
        raise ValueError('Unknown partial-label code.')
    values = logits[:, 0]
    terms = []
    if (labels == 1).any():
        terms.append(F.softplus(-values[labels == 1]).mean())
    if (labels == 0).any():
        terms.append(F.softplus(values[labels == 0]).mean())
    if not terms:
        raise ValueError('An unlabelled tile cannot supply a training loss.')
    return torch.stack(terms).mean()


def training_crop(patch, generator, side=128):
    if side < 32 or min(patch.rgb.shape[:2]) < side:
        raise ValueError('Invalid native training tile size.')
    positive = patch.labels == 1
    observed = positive if positive.any() and generator.random() < .6 else patch.labels == 0
    if not observed.any():
        observed = patch.labels != 255
    positions = np.argwhere(observed)
    if not len(positions):
        raise ValueError('An unlabelled patch cannot supply a training crop.')
    cy, cx = positions[generator.integers(len(positions))]
    cx += int(generator.integers(-side // 4, side // 4 + 1))
    cy += int(generator.integers(-side // 4, side // 4 + 1))
    x0 = int(np.clip(cx - side // 2, 0, patch.rgb.shape[1] - side))
    y0 = int(np.clip(cy - side // 2, 0, patch.rgb.shape[0] - side))
    rgb = patch.rgb[y0:y0 + side, x0:x0 + side].copy()
    labels = patch.labels[y0:y0 + side, x0:x0 + side].copy()
    turns = int(generator.integers(4))
    rgb, labels = np.rot90(rgb, turns), np.rot90(labels, turns)
    if generator.random() < .5:
        rgb, labels = np.flip(rgb, 1), np.flip(labels, 1)
    rgb = rgb.astype(np.float32) / 255
    # Photometric augmentation affects training inputs only; no photograph is retouched.
    gain = generator.uniform(.85, 1.15)
    tint = generator.uniform(-.025, .025, 3).astype(np.float32)
    rgb = np.clip(rgb * gain + tint, 0, 1)
    return np.ascontiguousarray((rgb * 2 - 1).transpose(2, 0, 1)), np.ascontiguousarray(labels)


def padded_tensor(rgb, side=256):
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not 1 <= min(rgb.shape[:2]) <= max(rgb.shape[:2]) <= side:
        raise ValueError('Expected an RGB8 crop fitting the fixed inference tile.')
    pad = ((0, side - rgb.shape[0]), (0, side - rgb.shape[1]), (0, 0))
    padded = np.pad(rgb, pad, mode='reflect' if min(rgb.shape[:2]) > 1 else 'edge')
    return np.ascontiguousarray((padded.astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None])
