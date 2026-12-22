"""Expanded observed-skin donor search; classical candidate construction, not a new AI."""
from dataclasses import replace

import cv2
import numpy as np

from training.repair_transport import DonorGroup, OFFSETS, SIDE
from training.transport_composition import harmonize

# Keep every original displacement first, including its tie-breaking order.
DENSE_OFFSETS = tuple(OFFSETS) + tuple((dx, dy) for dy in range(-48, 49, 6) for dx in range(-48, 49, 6)
                                      if (dx, dy) != (0, 0) and (dx, dy) not in OFFSETS)


def candidates(source, holes, skin):
    """Up to 288 translations, no rotations/resizing, preserving the original 24-offset subset."""
    if (source.dtype != np.uint8 or source.ndim != 3 or source.shape[2] != 3 or min(source.shape[:2]) < SIDE
            or holes.shape != source.shape[:2] or skin.shape != holes.shape or holes.dtype != bool or skin.dtype != bool
            or np.any(holes & ~skin)):
        raise ValueError("Aligned RGB8 and binary skin/holes inside skin are required.")
    visible = source.copy()
    visible[holes] = 0
    number, labels, stats, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=8)
    if number > 65:
        raise ValueError("At most 64 small components are supported in this research.")
    groups = []
    height, width = holes.shape
    for label in range(1, number):
        left, top, extent_x, extent_y, _ = stats[label]
        if max(extent_x, extent_y) > 25:
            raise ValueError("Components may be at most 25 pixels per side.")
        x = int(np.clip(left + extent_x // 2 - SIDE // 2, 0, width - SIDE))
        y = int(np.clip(top + extent_y // 2 - SIDE // 2, 0, height - SIDE))
        support = labels[y:y + SIDE, x:x + SIDE] == label
        if support[:2].any() or support[-2:].any() or support[:, :2].any() or support[:, -2:].any():
            raise ValueError("A two-pixel observed context at the image boundary is required.")
        expanded = cv2.dilate(support.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        known = ~holes[y:y + SIDE, x:x + SIDE]
        ring = expanded & ~support & known & skin[y:y + SIDE, x:x + SIDE]
        if not ring.any():
            raise ValueError("No observed skin boundary.")
        observed = visible[y:y + SIDE, x:x + SIDE]
        inputs, donors, offsets, corrections, scores = [], [], [], [], []
        for dx, dy in DENSE_OFFSETS:
            sx, sy = x + dx, y + dy
            if sx < 0 or sy < 0 or sx + SIDE > width or sy + SIDE > height:
                continue
            donor_known = ~holes[sy:sy + SIDE, sx:sx + SIDE]
            donor_skin = skin[sy:sy + SIDE, sx:sx + SIDE]
            if not np.all((donor_known & donor_skin)[expanded]):
                continue
            donor = visible[sy:sy + SIDE, sx:sx + SIDE].copy()
            correction = np.rint(np.median(observed[ring].astype(np.int16) - donor[ring], axis=0)).clip(-12, 12).astype(np.int16)
            donor = (donor.astype(np.int16) + correction).clip(0, 255).astype(np.uint8)
            donor[~donor_known] = 0
            features = np.concatenate((observed, donor, (support * 255).astype(np.uint8)[..., None],
                                       (known * 255).astype(np.uint8)[..., None], (donor_known * 255).astype(np.uint8)[..., None]), axis=2)
            inputs.append(features.transpose(2, 0, 1))
            donors.append(donor)
            offsets.append([dx, dy])
            corrections.append(correction.tolist())
            scores.append(float(np.abs(observed[ring].astype(np.float64) - donor[ring]).mean()))
        if not donors:
            raise ValueError("No fully observed skin donor in the expanded displacement set.")
        group = DonorGroup((x, y), support, np.stack(inputs), np.stack(donors), offsets, corrections, np.asarray(scores))
        legacy = sum(tuple(offset) in OFFSETS for offset in offsets)
        # Preserve the old matrix multiplication shape as well as donor ordering.
        fitted = np.concatenate([harmonize(observed, support, part) for part in
                                 (group.donors[:legacy], group.donors[legacy:]) if len(part)])
        group.inputs[:, 3:6] = fitted.transpose(0, 3, 1, 2)
        groups.append(replace(group, donors=fitted))
    return groups


def diagnostic_labels(source, group):
    """Vectorized reference-assisted costs and texture feasibility. Never inference features."""
    x, y = group.origin_xy
    reference = source[y:y + SIDE, x:x + SIDE].astype(np.float64)
    support = group.support
    result = np.broadcast_to(reference, group.donors.shape).copy()
    result[:, support] = group.donors[:, support]
    colour = np.abs(result[:, support] - reference[support]).mean((1, 2))
    cost_gradient, target_energy, result_energy = [], [], []
    for axis in (0, 1):
        a, b = np.diff(reference, axis=axis), np.diff(result, axis=axis + 1)
        touching = (support[1:] | support[:-1]) if axis == 0 else (support[:, 1:] | support[:, :-1])
        interior = (support[1:] & support[:-1]) if axis == 0 else (support[:, 1:] & support[:, :-1])
        cost_gradient.append(np.abs(b[:, touching] - a[touching]).mean((1, 2)))
        if interior.any():
            target_energy.append(np.abs(a[interior]).ravel())
            result_energy.append(np.abs(b[:, interior]).reshape(len(result), -1))
    costs = (colour + .2 * np.mean(cost_gradient, axis=0)).astype(np.float32)
    if not target_energy:
        return costs, [None] * len(result), []
    original = float(np.concatenate(target_energy).mean())
    predicted = np.concatenate(result_energy, axis=1).mean(1)
    if original:
        ratios = predicted / original
        feasible = np.flatnonzero((ratios >= .85) & (ratios <= 1.15)).tolist()
        return costs, ratios.tolist(), feasible
    return costs, [None] * len(result), np.flatnonzero(predicted == 0).tolist()
