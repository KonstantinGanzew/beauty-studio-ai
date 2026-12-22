"""Exact central output of the final convolution, retaining its one-pixel feature halo."""
import torch
from torch.nn import functional as F

from .skin_transfer import DecoderTail


def crop_features(feature, halo=192, size=384):
    if halo % 64 or halo < 64 or size % 64 or feature.ndim != 4:
        raise ValueError('Expected stride-aligned native context features.')
    start, stop = halo // 2 - 1, (halo + size) // 2 + 1
    result = feature[..., start:stop, start:stop].clone()
    if result.shape[-2:] != (size // 2 + 2, size // 2 + 2):
        raise ValueError('Feature halo extends outside the captured tensor.')
    return result


class ContextDecoderTail(DecoderTail):
    def forward(self, feature, image):
        if (image.ndim != 4 or image.shape[1] != 3 or image.shape[0] != feature.shape[0]
                or any(size % 2 for size in image.shape[-2:])
                or feature.shape[-2:] != tuple(size // 2 + 2 for size in image.shape[-2:])):
            raise ValueError('Feature halo must surround the native RGB center by one feature pixel.')
        decoded = self.dc_images_2(feature)[..., 1:-1, 1:-1]
        decoded = F.interpolate(decoded, scale_factor=2, mode='nearest')
        return self.dc_images_1(torch.cat((decoded, image), dim=1))
