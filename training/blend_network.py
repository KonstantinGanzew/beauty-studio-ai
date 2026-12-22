"""Fixed-input port of ModelScope's learned skin blend map network.

Copyright (c) Alibaba, Inc. and its affiliates. Derived from unet_deploy.py at
ModelScope d5e038e15ac9166ba23091c07265b165b8b5543e, Apache-2.0.
Changes: fixed 512-pixel inference, no initializer or warning suppression;
unused auxiliary heads retained for strict state transfer. See THIRD_PARTY_NOTICES.md.
"""
import torch
from torch import nn


class DoubleConv(nn.Module):
    def __init__(self, source, target):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(source, target, 3, padding=1), nn.BatchNorm2d(target),
                                  nn.ReLU(inplace=True), nn.Conv2d(target, target, 3, padding=1),
                                  nn.BatchNorm2d(target), nn.ReLU(inplace=True))

    def forward(self, image):
        return self.conv(image)


class InConv(nn.Module):
    def __init__(self, source, target):
        super().__init__()
        self.conv = DoubleConv(source, target)

    def forward(self, image):
        return self.conv(image)


class Down(nn.Module):
    def __init__(self, source, target):
        super().__init__()
        self.mpconv = nn.Sequential(nn.MaxPool2d(2), DoubleConv(source, target))

    def forward(self, image):
        return self.mpconv(image)


class Up(nn.Module):
    def __init__(self, source, target):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = DoubleConv(source, target)

    def forward(self, image, skip):
        # Fixed 512 input is divisible by 16: upstream padding is identically zero.
        return self.conv(torch.cat((skip, self.up(image)), dim=1))


class OutConv(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.conv = nn.Conv2d(source, 3, 1)

    def forward(self, image):
        return self.conv(image)


class BlendUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.inc = InConv(3, 64)
        self.down1, self.down2 = Down(64, 128), Down(128, 256)
        self.down3, self.down4 = Down(256, 512), Down(512, 512)
        self.up1, self.up2 = Up(1024, 256), Up(512, 128)
        self.up3, self.up4 = Up(256, 64), Up(128, 64)
        self.outc = OutConv(64)
        self.dsoutc4, self.dsoutc3 = OutConv(256), OutConv(128)
        self.dsoutc2, self.dsoutc1 = OutConv(64), OutConv(64)
        self.sigmoid = nn.Sigmoid()

    def forward(self, image):
        first = self.inc(image)
        second = self.down1(first)
        third = self.down2(second)
        fourth = self.down3(third)
        fifth = self.down4(fourth)
        result = self.up1(fifth, fourth)
        result = self.up2(result, third)
        result = self.up3(result, second)
        result = self.up4(result, first)
        return self.sigmoid(self.outc(result))


class BlendInput(nn.Module):
    def __init__(self, generator):
        super().__init__()
        self.generator = generator

    def forward(self, image):
        return self.generator((image / 255. - .5) * 2)
