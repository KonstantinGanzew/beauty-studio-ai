"""Blend two learned outputs; target-assisted coefficients are diagnostic only."""
import cv2
import numpy as np


def mix(first, second, weight):
    if first.dtype != np.uint8 or second.dtype != np.uint8 or first.shape != second.shape or first.ndim != 3 or first.shape[2] != 3:
        raise ValueError("Two aligned RGB8 predictions required.")
    alpha = np.asarray(weight, dtype=np.float64)
    if alpha.ndim == 2:
        if alpha.shape != first.shape[:2]:
            raise ValueError("Coefficient map differs from image.")
        alpha = alpha[..., None]
    elif alpha.ndim != 0:
        raise ValueError("Use a scalar or one coefficient per pixel.")
    if not np.isfinite(alpha).all() or alpha.min() < 0 or alpha.max() > 1:
        raise ValueError("Mixing coefficients must be finite and within 0..1.")
    return np.rint(first.astype(np.float64) + (second.astype(np.float64) - first) * alpha).clip(0, 255).astype(np.uint8)


def component_oracle(reference, first, second, holes, constrained):
    """Best sampled scalar per component, USING TARGETS: not deployable inference.

    The 101-point grid is a finite diagnostic, not a proof over all continuous
    or spatially varying mixtures. Infeasible texture constraints are disclosed.
    """
    if reference.shape != first.shape or reference.dtype != np.uint8 or holes.dtype != np.bool_ or holes.shape != reference.shape[:2]:
        raise ValueError("Aligned original RGB8 and binary holes required for diagnostic.")
    if not np.array_equal(first[~holes], reference[~holes]) or not np.array_equal(second[~holes], reference[~holes]):
        raise ValueError("Candidate endpoints change protected pixels.")
    count, labels, stats, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=8)
    output = reference.copy()
    coefficients = np.zeros(holes.shape, np.float64)
    rows = []
    weights = np.linspace(0, 1, 101)
    for label in range(1, count):
        x, y, width, height = (int(value) for value in stats[label, :4])
        area = np.s_[y:y + height, x:x + width]
        selected = labels[area] == label
        a, b, target = first[area].astype(np.float64), second[area].astype(np.float64), reference[area].astype(np.float64)
        predicted = np.rint(a[None] + (b - a)[None] * weights[:, None, None, None]).clip(0, 255)
        errors = np.abs(predicted[:, selected] - target[selected][None]).mean(axis=(1, 2))
        energies, target_energies = [], []
        for axis in (0, 1):
            interior = (selected[1:] & selected[:-1]) if axis == 0 else (selected[:, 1:] & selected[:, :-1])
            if interior.any():
                energies.append(np.abs(np.diff(predicted, axis=axis + 1))[:, interior].reshape(101, -1))
                target_energies.append(np.abs(np.diff(target, axis=axis))[interior].ravel())
        if not energies:
            raise ValueError("Need at least one internal neighbour pair for the texture diagnostic.")
        energy = np.concatenate(energies, axis=1).mean(axis=1)
        original_energy = float(np.concatenate(target_energies).mean())
        if original_energy > 0:
            ratios = energy / original_energy
            feasible = (ratios >= .85) & (ratios <= 1.15)
        else:
            ratios = np.full(101, np.nan)
            feasible = energy == 0
        available = np.flatnonzero(feasible) if constrained and feasible.any() else np.arange(101)
        best = int(available[np.argmin(errors[available])])
        output[area][selected] = predicted[best][selected].astype(np.uint8)
        coefficients[area][selected] = weights[best]
        rows.append({"label": label, "pixels": int(selected.sum()), "weight": float(weights[best]),
                     "mae_rgb8": float(errors[best]), "target_gradient_rgb8": original_energy,
                     "gradient_energy_ratio": float(ratios[best]) if original_energy else None,
                     "texture_feasible_weights": int(feasible.sum()), "texture_constraint_met": bool(feasible[best]),
                     "fallback_to_unconstrained": bool(constrained and not feasible.any())})
    return output, coefficients, rows
