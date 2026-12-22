"""ModelScope DetectionUNet port for annotation proposals, never automatic approval.

Derived from Alibaba ModelScope detection_module.py / detection_unet_in.py,
commit d5e038e15ac9166ba23091c07265b165b8b5543e. Copyright (c) Alibaba, Inc.
and its affiliates. Apache-2.0; see licenses/Apache-2.0.txt.
Changes: fixed inference architecture, no random initializer dependency, and an
RGB/resize/sigmoid wrapper. Original state-dict names and learned tensors retained.
"""
import torch
from torch import nn
from torch.nn import functional as F


class ConvBNActiv(nn.Module):
    def __init__(self, source, target, *, down=False, bn=True, leaky=False):
        super().__init__()
        self.conv = nn.Conv2d(source, target, 3, stride=2 if down else 1, padding=1, bias=False)
        if bn:
            self.bn = nn.BatchNorm2d(target)
        self.activation = nn.LeakyReLU(.2) if leaky else nn.ReLU()

    def forward(self, image):
        result = self.conv(image)
        if hasattr(self, "bn"):
            result = self.bn(result)
        return self.activation(result)


class DetectionUNet(nn.Module):
    def __init__(self):
        super().__init__()
        channels = [3, 64, 128, 256, 512, 512, 512]
        for index in range(1, 7):
            setattr(self, f"ec_images_{index}", ConvBNActiv(channels[index - 1], channels[index],
                                                           down=True, bn=index != 1))
        for index in range(6, 1, -1):
            setattr(self, f"dc_images_{index}", ConvBNActiv(channels[index] + channels[index - 1],
                                                           channels[index - 1], leaky=True))
        self.dc_images_1 = nn.Conv2d(64 + 3, 1, 1)

    def forward(self, image):
        encoded = [image]
        for index in range(1, 7):
            encoded.append(getattr(self, f"ec_images_{index}")(encoded[-1]))
        result = encoded[-1]
        for index in range(6, 0, -1):
            result = F.interpolate(result, scale_factor=2, mode="nearest")
            result = getattr(self, f"dc_images_{index}")(torch.cat((result, encoded[index - 1]), dim=1))
        return result


class ProposalNetwork(nn.Module):
    def __init__(self, detector):
        super().__init__()
        self.detector = detector

    def forward(self, image):
        normalized = (image / 255. - .5) * 2
        normalized = F.interpolate(normalized, size=(768, 768), mode="bilinear", align_corners=True)
        probability = torch.sigmoid(self.detector(normalized))
        return F.interpolate(probability, size=image.shape[2:], mode="nearest")
