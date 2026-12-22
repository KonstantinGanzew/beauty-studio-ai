"""Trainable U-Net for temporary skin-defect segmentation, not image smoothing."""
import torch
from torch import nn
from torch.nn import functional as F


def block(input_channels, output_channels):
    return nn.Sequential(
        nn.Conv2d(input_channels, output_channels, 3, padding=1),
        nn.GroupNorm(4, output_channels), nn.SiLU(),
        nn.Conv2d(output_channels, output_channels, 3, padding=1),
        nn.GroupNorm(4, output_channels), nn.SiLU(),
    )


class DefectUNet(nn.Module):
    def __init__(self, width=24):
        super().__init__()
        self.encoder1 = block(3, width)
        self.encoder2 = block(width, width * 2)
        self.encoder3 = block(width * 2, width * 4)
        self.middle = block(width * 4, width * 8)
        self.decoder3 = block(width * 12, width * 4)
        self.decoder2 = block(width * 6, width * 2)
        self.decoder1 = block(width * 3, width)
        self.output = nn.Conv2d(width, 1, 1)

    def forward(self, image):
        first = self.encoder1(image)
        second = self.encoder2(F.avg_pool2d(first, 2))
        third = self.encoder3(F.avg_pool2d(second, 2))
        middle = self.middle(F.avg_pool2d(third, 2))
        third_out = self.decoder3(torch.cat([F.interpolate(middle, scale_factor=2, mode="nearest"), third], 1))
        second_out = self.decoder2(torch.cat([F.interpolate(third_out, scale_factor=2, mode="nearest"), second], 1))
        return self.output(self.decoder1(torch.cat([F.interpolate(second_out, scale_factor=2, mode="nearest"), first], 1)))
