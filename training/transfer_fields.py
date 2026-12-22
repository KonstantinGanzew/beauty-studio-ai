"""Frozen ModelScope retouch features with a newly trained bounded field head.

Backbone: Alibaba / ModelScope BlendUNet, Apache-2.0; see blend_network.py.
Changes: expose decoder features, freeze weights and BatchNorm statistics, learn
specialized log-domain color/exposure fields instead of an RGB blend map.
"""
import torch
from torch import nn
from torch.nn import functional as F

from beautystudio.photometric import CHANNELS
from .blend_network import BlendUNet
from .field_network import srgb_to_linear


class BlendTransferFieldNet(nn.Module):
    def __init__(self, module, width=16, limit=.5):
        super().__init__()
        if module not in ('skin_tone', 'dodge_burn') or width != 16 or not 0 < limit <= 1:
            raise ValueError('Unsupported transfer-field architecture.')
        self.module_name, self.limit = module, limit
        self.backbone = BlendUNet()
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        self.head = nn.Sequential(nn.Conv2d(64 + 19, 64, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(64, 32, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(32, CHANNELS[module], 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def train(self, mode=True):
        super().train(mode)
        # Freezing parameters alone does not freeze BatchNorm's running buffers.
        self.backbone.eval()
        return self

    def forward(self, image):
        first = self.backbone.inc(image[:, :3] * 2 - 1)
        second = self.backbone.down1(first)
        third = self.backbone.down2(second)
        fourth = self.backbone.down3(third)
        fifth = self.backbone.down4(fourth)
        features = self.backbone.up1(fifth, fourth)
        features = self.backbone.up2(features, third)
        features = self.backbone.up3(features, second)
        features = F.avg_pool2d(self.backbone.up4(features, first), 8)
        coarse = F.avg_pool2d(image, 8)
        mask = coarse[:, 3:4]
        linear = srgb_to_linear(image[:, :3]).clamp_min(.001)
        luminance = (linear * linear.new_tensor([.2126, .7152, .0722]).view(1, 3, 1, 1)).sum(dim=1, keepdim=True)
        photo = F.avg_pool2d(torch.cat((torch.log2(luminance),
                            torch.log2(linear[:, [0, 2]] / linear[:, 1:2])), dim=1), 8) * .25
        mean = (photo * mask).sum(dim=(2, 3), keepdim=True) / mask.sum(dim=(2, 3), keepdim=True).clamp_min(1)
        inputs = [features, coarse * 2 - 1, photo, photo - mean]
        for size in (3, 7, 15):
            weight = F.avg_pool2d(mask, size, stride=1, padding=size // 2)
            local = F.avg_pool2d(photo * mask, size, stride=1, padding=size // 2) / weight.clamp_min(1e-6)
            # Pooled images are analysis features, never the retouched photograph.
            inputs.append((photo - local) * mask)
        return torch.tanh(self.head(torch.cat(inputs, dim=1))) * self.limit
