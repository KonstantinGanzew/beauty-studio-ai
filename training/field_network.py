"""CNN predicts coarse correction fields, not replacement RGB or blurred skin."""
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from beautystudio.photometric import CHANNELS, SATURATION_LINEAR


class RetouchFieldNet(nn.Module):
    def __init__(self, module, width=16, limit=0.5):
        super().__init__()
        if module not in CHANNELS or width % 4 or not 0 < limit <= 1:
            raise ValueError("Invalid retouch-field architecture.")
        self.module_name, self.limit = module, limit
        layers = []
        channels = 4  # Source sRGB and editable support.
        for output in (width, width * 2, width * 4):
            layers.extend((nn.Conv2d(channels, output, 3, stride=2, padding=1),
                           nn.GroupNorm(4, output), nn.SiLU()))
            channels = output
        self.encoder = nn.Sequential(*layers)
        self.local = nn.Conv2d(channels, channels, 3, padding=1)
        self.context = nn.Conv2d(channels, channels, 1)
        # Preserve absolute/relative color that feature normalization can discard.
        self.output = nn.Conv2d(channels + 7, CHANNELS[module], 1)
        # Identity at initialization; learning must produce the nonzero correction.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, image):
        features = self.encoder(image)
        features = F.silu(self.local(features) + self.context(features.mean(dim=(2, 3), keepdim=True)))
        coarse = F.avg_pool2d(image, 8)
        relative = coarse[:, :3] - coarse[:, :3].mean(dim=(2, 3), keepdim=True)
        combined = torch.cat((features, coarse * 2 - 1, relative * 4), dim=1)
        field = torch.tanh(self.output(combined)) * self.limit
        return field.clamp_min(0) if self.module_name == "mattifier" else field


class ContextFieldNet(RetouchFieldNet):
    """Wider learned spatial context for bounded fields; original pixels are rendered separately."""
    def __init__(self, module, width=16, limit=0.5):
        super().__init__(module, width, limit)
        channels = width * 4
        self.spatial_context = nn.ModuleList([
            nn.Sequential(nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation),
                          nn.GroupNorm(4, channels), nn.SiLU()) for dilation in (1, 2, 4)])

    def forward(self, image):
        features = self.encoder(image)
        for block in self.spatial_context:
            features = features + block(features)
        features = F.silu(self.local(features) + self.context(features.mean(dim=(2, 3), keepdim=True)))
        coarse = F.avg_pool2d(image, 8)
        relative = coarse[:, :3] - coarse[:, :3].mean(dim=(2, 3), keepdim=True)
        combined = torch.cat((features, coarse * 2 - 1, relative * 4), dim=1)
        field = torch.tanh(self.output(combined)) * self.limit
        return field.clamp_min(0) if self.module_name == "mattifier" else field


def create_field_model(architecture, module, width=16, limit=.5):
    if architecture == "retouch-field-blend-transfer-v1":
        from .transfer_fields import BlendTransferFieldNet
        return BlendTransferFieldNet(module, width, limit)
    classes = {"retouch-field-v1": RetouchFieldNet, "retouch-field-context-v2": ContextFieldNet,
               "retouch-field-pyramid-v3": PyramidFieldNet,
               "retouch-field-local-contrast-v4": LocalContrastFieldNet}
    if architecture not in classes:
        raise ValueError("Unsupported field architecture.")
    return classes[architecture](module, width, limit)


class PyramidFieldNet(nn.Module):
    """Learn bounded correction maps with face-wide context and explicit photometric features.

    Pooling constructs network features only. The output is a coarse field, never
    a filtered/replacement portrait; the original pixels are rendered separately.
    No feature normalization discards the amplitude of a color/light disturbance.
    """
    @staticmethod
    def block(inputs, outputs, stride=1):
        return nn.Sequential(nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1), nn.SiLU(),
                             nn.Conv2d(outputs, outputs, 3, padding=1), nn.SiLU())

    def __init__(self, module, width=16, limit=.5):
        super().__init__()
        if module not in ("skin_tone", "dodge_burn") or width < 4 or width % 4 or not 0 < limit <= 1:
            raise ValueError("Invalid photometric pyramid architecture.")
        self.module_name, self.limit = module, limit

        block = self.block
        self.encoder = nn.Sequential(block(4, width, 2), block(width, width * 2, 2),
                                     block(width * 2, width * 4, 2))
        self.down1 = block(width * 4, width * 6, 2)
        self.down2 = block(width * 6, width * 8, 2)
        self.up1 = block(width * 14, width * 6)
        self.up2 = block(width * 10, width * 4)
        self.head = nn.Sequential(nn.Conv2d(width * 4 + 10, width * 4, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(width * 4, CHANNELS[module], 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, image):
        local = self.encoder(image * 2 - 1)
        middle = self.down1(local)
        deep = self.down2(middle)
        up = self.up1(torch.cat((middle, F.interpolate(deep, size=middle.shape[-2:], mode="nearest")), dim=1))
        up = self.up2(torch.cat((local, F.interpolate(up, size=local.shape[-2:], mode="nearest")), dim=1))
        linear = srgb_to_linear(image[:, :3]).clamp_min(.001)
        luminance = (linear * linear.new_tensor([.2126, .7152, .0722]).view(1, 3, 1, 1)).sum(dim=1, keepdim=True)
        photo = torch.cat((torch.log2(luminance), torch.log2(linear[:, [0, 2]] / linear[:, 1:2])), dim=1)
        photo = F.avg_pool2d(photo, 8) * .25
        coarse = F.avg_pool2d(image, 8)
        mask = coarse[:, 3:4]
        mean = (photo * mask).sum(dim=(2, 3), keepdim=True) / mask.sum(dim=(2, 3), keepdim=True).clamp_min(1)
        return torch.tanh(self.head(torch.cat((up, coarse * 2 - 1, photo, photo - mean), dim=1))) * self.limit


def masked_local_contrasts(photo, mask, sizes=(3, 7, 15)):
    """Analysis features only: local log-color/light deviations on valid skin.

    Excluded pixels never contribute to a local mean. Pooling is not applied
    to the rendered photograph; a learned head must predict every correction.
    """
    features = []
    for size in sizes:
        weight = F.avg_pool2d(mask, size, stride=1, padding=size // 2)
        mean = F.avg_pool2d(photo * mask, size, stride=1, padding=size // 2) / weight.clamp_min(1e-8)
        features.extend(((photo - mean) * mask, weight))
    return torch.cat(features, dim=1)


class LocalContrastFieldNet(PyramidFieldNet):
    """Learn correction fields using masked local contrast at three skin scales."""
    @staticmethod
    def block(inputs, outputs, stride=1):
        # Normalize learned features for stable optimization. Explicit color /
        # exposure statistics bypass this normalization and retain amplitude.
        return nn.Sequential(nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1),
                             nn.GroupNorm(4, outputs), nn.SiLU(),
                             nn.Conv2d(outputs, outputs, 3, padding=1),
                             nn.GroupNorm(4, outputs), nn.SiLU())

    def __init__(self, module, width=16, limit=.5):
        super().__init__(module, width, limit)
        self.head = nn.Sequential(nn.Conv2d(width * 4 + 22, width * 4, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(width * 4, CHANNELS[module], 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, image):
        local = self.encoder(image * 2 - 1)
        middle = self.down1(local)
        deep = self.down2(middle)
        up = self.up1(torch.cat((middle, F.interpolate(deep, size=middle.shape[-2:], mode='nearest')), dim=1))
        up = self.up2(torch.cat((local, F.interpolate(up, size=local.shape[-2:], mode='nearest')), dim=1))
        linear = srgb_to_linear(image[:, :3]).clamp_min(.001)
        luminance = (linear * linear.new_tensor([.2126, .7152, .0722]).view(1, 3, 1, 1)).sum(dim=1, keepdim=True)
        photo = torch.cat((torch.log2(luminance), torch.log2(linear[:, [0, 2]] / linear[:, 1:2])), dim=1)
        coarse = F.avg_pool2d(image, 8)
        mask = coarse[:, 3:4]
        # Coarse cells at skin boundaries also use valid-pixel means. Otherwise
        # lip/hair/background color would enter the feature before masking.
        photo = F.avg_pool2d(photo * image[:, 3:4], 8) / mask.clamp_min(1e-8) * .25
        mean = (photo * mask).sum(dim=(2, 3), keepdim=True) / mask.sum(dim=(2, 3), keepdim=True).clamp_min(1)
        analysis = torch.cat((coarse * 2 - 1, photo, photo - mean, masked_local_contrasts(photo, mask)), dim=1)
        return torch.tanh(self.head(torch.cat((up, analysis), dim=1))) * self.limit


def srgb_to_linear(rgb):
    return torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + .055) / 1.055).pow(2.4))


@lru_cache(maxsize=32)
def interpolation_weights(input_size, output_size, device, dtype):
    position = ((torch.arange(output_size, dtype=torch.float64) + .5)
                * input_size / output_size - .5).clamp(0, input_size - 1)
    low = position.floor().long()
    high = (low + 1).clamp_max(input_size - 1)
    fraction = position - low
    weights = (F.one_hot(low, input_size) * (1 - fraction[:, None])
               + F.one_hot(high, input_size) * fraction[:, None])
    return weights.to(device=device, dtype=dtype)


def resize_fields(fields, size):
    # Fixed separable linear matrices give a deterministic CUDA backward via GEMM.
    height = interpolation_weights(fields.shape[-2], size[0], fields.device, fields.dtype)
    width = interpolation_weights(fields.shape[-1], size[1], fields.device, fields.dtype)
    resized = torch.matmul(torch.matmul(height, fields.flatten(0, 1)), width.T)
    return resized.reshape(fields.shape[0], fields.shape[1], *size)


def render_linear(rgb, fields, module):
    """NCHW differentiable counterpart of beautystudio.photometric.render_linear."""
    fields = resize_fields(fields, rgb.shape[-2:])
    if module == "mattifier":
        corrected = rgb - torch.minimum(fields.clamp_min(0), rgb * .8)
        return torch.where(rgb.amax(dim=1, keepdim=True) >= SATURATION_LINEAR, rgb, corrected)
    if module == "dodge_burn":
        headroom = torch.log2(1 / rgb.amax(dim=1, keepdim=True).clamp_min(1e-8))
        return rgb * torch.exp2(torch.minimum(fields, headroom))
    if module != "skin_tone":
        raise ValueError("Unsupported photometric module.")
    gains = torch.cat((fields[:, :1], torch.zeros_like(fields[:, :1]), fields[:, 1:2]), dim=1)
    adjusted = rgb * torch.exp2(gains)
    luma = rgb.new_tensor([.2126, .7152, .0722]).view(1, 3, 1, 1)
    luminance = (rgb * luma).sum(dim=1, keepdim=True)
    adjusted = adjusted * luminance / (adjusted * luma).sum(dim=1, keepdim=True).clamp_min(1e-8)
    chroma = adjusted - luminance
    bound = torch.where(chroma > 0, (1 - luminance) / chroma.clamp_min(1e-8), torch.ones_like(chroma))
    compression = bound.amin(dim=1, keepdim=True).clamp_max(1)
    return (luminance + chroma * compression).clamp(0, 1)
