"""Frozen ModelScope features and the final spatial decoder block for sparse research."""
import copy
import hashlib

import torch
from torch import nn
from torch.nn import functional as F


def normalized(rgb, device):
    return torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].to(device).float()/127.5-1


def capture_input(model, image, layer):
    captured = []
    hook = getattr(model, layer).register_forward_pre_hook(lambda module, inputs: captured.append(inputs[0].detach()))
    try:
        with torch.no_grad():
            logits = model(image)
    finally:
        hook.remove()
    if len(captured) != 1:
        raise ValueError('Expected exactly one invocation of the selected decoder layer.')
    return captured[0], logits.detach()


class DecoderTail(nn.Module):
    """One learned 3x3 spatial decoder stage and the original 1x1 classifier."""
    def __init__(self, detector):
        super().__init__()
        self.dc_images_2 = copy.deepcopy(detector.dc_images_2)
        self.dc_images_1 = copy.deepcopy(detector.dc_images_1)
        self.requires_grad_(True)
        self.eval()  # Frozen BatchNorm statistics; affine parameters remain trainable.

    def forward(self, feature, image):
        decoded = F.interpolate(self.dc_images_2(feature), scale_factor=2, mode='nearest')
        return self.dc_images_1(torch.cat((decoded, image), dim=1))

    def install(self, detector):
        detector.dc_images_2.load_state_dict(self.dc_images_2.state_dict(), strict=True)
        detector.dc_images_1.load_state_dict(self.dc_images_1.state_dict(), strict=True)


def frozen_digest(model, allowed_prefixes=('dc_images_1.',)):
    checksum = hashlib.sha256()
    for key, tensor in model.state_dict().items():
        # Running moments/counters must remain frozen even in an adapted block.
        buffer = key.endswith(('running_mean', 'running_var', 'num_batches_tracked'))
        if buffer or not key.startswith(allowed_prefixes):
            checksum.update(key.encode('utf-8'))
            checksum.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return checksum.hexdigest()


def standardize(features):
    mean = features.mean(dim=0)
    scale = features.std(dim=0, correction=0).clamp_min(1e-6)
    return mean, scale


def to_standardized(weight, bias, mean, scale):
    return weight*scale, bias+(weight*mean).sum()


def from_standardized(weight, bias, mean, scale):
    native = weight/scale
    return native, bias-(native*mean).sum()
