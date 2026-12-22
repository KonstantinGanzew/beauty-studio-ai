"""Differentiable internal-detail energy and matched reconstruction measurements."""
import torch


def internal_energy(rgb, holes):
    total = rgb.new_zeros(rgb.shape[0])
    count = rgb.new_zeros(rgb.shape[0])
    for axis in (2, 3):
        weight = (holes[:, :, 1:] * holes[:, :, :-1]) if axis == 2 else (holes[:, :, :, 1:] * holes[:, :, :, :-1])
        total = total + (torch.diff(rgb, dim=axis).abs() * weight).sum((1, 2, 3))
        count = count + weight.sum((1, 2, 3)) * rgb.shape[1]
    return total / count.clamp_min(1)


def texture_energy_loss(restored, target, holes, floor=1 / 255):
    if floor <= 0:
        raise ValueError("Positive gradient floor required.")
    actual, expected = internal_energy(restored, holes), internal_energy(target, holes)
    return torch.log((actual + floor) / (expected + floor)).square().mean()


def tensor_observations(reference, restored, holes):
    # Quantize like the exported RGB8 comparison before measuring differences.
    target, result = reference.mul(255).round(), restored.clamp(0, 1).mul(255).round()
    difference = (target - result).abs()
    mae = (difference * holes).sum() / (holes.sum() * 3)
    total, count = 0, 0
    for axis in (2, 3):
        weight = (holes[:, :, 1:] * holes[:, :, :-1]) if axis == 2 else (holes[:, :, :, 1:] * holes[:, :, :, :-1])
        error = (torch.diff(target, dim=axis) - torch.diff(result, dim=axis)).abs()
        total, count = total + (error * weight).sum(), count + 3 * weight.sum()
    a, b = internal_energy(target, holes), internal_energy(result, holes)
    assert a.numel() == b.numel() == 1 and float(a[0]) > 0
    return {"missing_mae_rgb8": float(mae), "gradient_error_rgb8": float(total / count),
            "target_gradient_rgb8": float(a[0]), "result_gradient_rgb8": float(b[0]),
            "gradient_energy_ratio": float(b[0] / a[0]), "outside_max_rgb8": int((difference * (1 - holes)).max())}
