"""Mask-conditioned learned restoration of missing native skin pixels; no defect detection."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ARCHITECTURE = "native-masked-repair-unet24-v1"


def block(incoming, outgoing):
    return nn.Sequential(nn.Conv2d(incoming, outgoing, 3, padding=1), nn.GroupNorm(4, outgoing), nn.SiLU(),
                         nn.Conv2d(outgoing, outgoing, 3, padding=1), nn.GroupNorm(4, outgoing), nn.SiLU())


class LocalRepairNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = block(4, 24)
        self.second = block(24, 48)
        self.middle = block(48, 96)
        self.up_second = block(144, 48)
        self.up_first = block(72, 24)
        self.output = nn.Conv2d(24, 3, 1)

    def forward(self, image, holes):
        # Hidden RGB is removed inside the graph, including for exported inference.
        visible = image * (1 - holes)
        first = self.first(torch.cat((visible, holes), 1))
        second = self.second(F.avg_pool2d(first, 2))
        middle = self.middle(F.avg_pool2d(second, 2))
        up_second = self.up_second(torch.cat((F.interpolate(middle, scale_factor=2, mode="nearest"), second), 1))
        restored = self.output(self.up_first(torch.cat((F.interpolate(up_second, scale_factor=2, mode="nearest"), first), 1))).sigmoid()
        return visible + restored * holes


def repair_loss(result, target, holes, gradient_weight=.2):
    """Per-image missing-pixel RGB and boundary/interior finite-difference losses."""
    counts = holes.sum((1, 2, 3)).clamp_min(1)
    colour = ((result - target).abs() * holes).sum((1, 2, 3)) / (3 * counts)
    gradient = 0
    for axis in (2, 3):
        predicted, reference = torch.diff(result, dim=axis), torch.diff(target, dim=axis)
        if axis == 2:
            support = torch.maximum(holes[:, :, 1:], holes[:, :, :-1])
        else:
            support = torch.maximum(holes[:, :, :, 1:], holes[:, :, :, :-1])
        gradient = gradient + ((predicted - reference).abs() * support).sum((1, 2, 3)) / (3 * support.sum((1, 2, 3)).clamp_min(1))
    return (colour + gradient_weight * gradient / 2).mean()


def observations(reference, restored, holes):
    if (reference.dtype != np.uint8 or restored.dtype != np.uint8 or reference.shape != restored.shape
            or reference.ndim != 3 or reference.shape[2] != 3 or holes.dtype != np.bool_
            or holes.shape != reference.shape[:2]):
        raise ValueError("Expected aligned RGB8 and binary missing-pixel mask.")
    target, result = reference.astype(np.float64), restored.astype(np.float64)
    delta = np.abs(result - target)
    gradient_errors, target_energy, result_energy = [], [], []
    for axis in (0, 1):
        a, b = np.diff(target, axis=axis), np.diff(result, axis=axis)
        # Texture measured only where both neighbouring pixels were missing.
        selected = (holes[1:] & holes[:-1]) if axis == 0 else (holes[:, 1:] & holes[:, :-1])
        if selected.any():
            gradient_errors.append(np.abs(a[selected] - b[selected]).ravel())
            target_energy.append(np.abs(a[selected]).ravel())
            result_energy.append(np.abs(b[selected]).ravel())
    original_gradient = float(np.concatenate(target_energy).mean()) if target_energy else None
    predicted_gradient = float(np.concatenate(result_energy).mean()) if result_energy else None
    return {"missing_pixels": int(holes.sum()), "missing_mae_rgb8": float(delta[holes].mean()) if holes.any() else None,
            "outside_max_rgb8": int(delta[~holes].max(initial=0)),
            "gradient_error_rgb8": float(np.concatenate(gradient_errors).mean()) if gradient_errors else None,
            "target_gradient_rgb8": original_gradient, "result_gradient_rgb8": predicted_gradient,
            "gradient_energy_ratio": predicted_gradient / original_gradient if original_gradient else None}
