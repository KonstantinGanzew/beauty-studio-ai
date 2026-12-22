# SPDX-License-Identifier: Apache-2.0
# Architecture adapted from OpenMMLab MMSegmentation ResNetV1c/FPN/FPNHead.
# Original: https://github.com/open-mmlab/mmsegmentation (Apache-2.0).
# 2026 adaptation: inference-only modules with the upstream checkpoint key names.
"""CPU-exportable EasyPortrait ResNet50-v1c + FPN, without MMCV native extensions."""
from torch import nn
from torch.nn import functional as F


class ConvModule(nn.Module):
    def __init__(self, source, target, kernel, norm=False):
        super().__init__()
        self.conv = nn.Conv2d(source, target, kernel, padding=kernel // 2, bias=not norm)
        self.bn = nn.BatchNorm2d(target) if norm else None

    def forward(self, x):
        x = self.conv(x)
        return F.relu(self.bn(x)) if self.bn is not None else x


class Bottleneck(nn.Module):
    def __init__(self, source, planes, stride=1):
        super().__init__()
        target = planes * 4
        self.conv1 = nn.Conv2d(source, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, target, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(target)
        self.downsample = (nn.Sequential(nn.Conv2d(source, target, 1, stride=stride, bias=False),
                                        nn.BatchNorm2d(target)) if stride != 1 or source != target else None)

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        return F.relu(self.bn3(self.conv3(out)) + identity)


class ResNetV1c(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(),
                                  nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(),
                                  nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU())
        source = 64
        for index, (planes, count) in enumerate(zip((64, 128, 256, 512), (3, 4, 6, 3), strict=True)):
            blocks = [Bottleneck(source, planes, 1 if index == 0 else 2)]
            blocks.extend(Bottleneck(planes * 4, planes) for _ in range(count - 1))
            setattr(self, f"layer{index + 1}", nn.Sequential(*blocks))
            source = planes * 4

    def forward(self, x):
        x = F.max_pool2d(self.stem(x), 3, stride=2, padding=1)
        outputs = []
        for index in range(1, 5):
            x = getattr(self, f"layer{index}")(x)
            outputs.append(x)
        return outputs


class FPN(nn.Module):
    def __init__(self):
        super().__init__()
        self.lateral_convs = nn.ModuleList(ConvModule(c, 256, 1) for c in (256, 512, 1024, 2048))
        self.fpn_convs = nn.ModuleList(ConvModule(256, 256, 3) for _ in range(4))

    def forward(self, features):
        lateral = [module(features[i]) for i, module in enumerate(self.lateral_convs)]
        for i in range(3, 0, -1):
            lateral[i - 1] = lateral[i - 1] + F.interpolate(lateral[i], size=lateral[i - 1].shape[-2:], mode="nearest")
        return [module(lateral[i]) for i, module in enumerate(self.fpn_convs)]


class FPNHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_seg = nn.Conv2d(128, 8, 1)
        self.scale_heads = nn.ModuleList()
        for index in range(4):
            layers = []
            for block in range(max(1, index)):
                layers.append(ConvModule(256 if block == 0 else 128, 128, 3, norm=True))
                if index:
                    layers.append(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False))
            self.scale_heads.append(nn.Sequential(*layers))

    def forward(self, features):
        output = self.scale_heads[0](features[0])
        for index in range(1, 4):
            output = output + F.interpolate(self.scale_heads[index](features[index]), size=output.shape[-2:],
                                             mode="bilinear", align_corners=False)
        return self.conv_seg(output)  # Upstream Dropout2d is identity in eval mode.


class EasyPortraitFPN(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = ResNetV1c()
        self.neck = FPN()
        self.decode_head = FPNHead()

    def forward(self, image):
        return self.decode_head(self.neck(self.backbone(image)))
