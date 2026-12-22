"""Source-only native donor patches for a learned ranker; no hidden RGB in its inputs."""
from dataclasses import dataclass

import cv2
import numpy as np

OFFSETS = [(dx * distance, dy * distance) for distance in (24, 36, 48)
           for dx, dy in ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))]
SIDE = 48


@dataclass
class DonorGroup:
    origin_xy: tuple
    support: np.ndarray
    inputs: np.ndarray
    donors: np.ndarray
    offsets_xy: list
    corrections_rgb8: list
    boundary_scores: np.ndarray


def candidates(source, holes, skin):
    """One fixed-offset donor group per mask component. Empty groups fail explicitly."""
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
            raise ValueError("Transport research supports components of at most 25 pixels per side.")
        x = int(np.clip(left + extent_x // 2 - SIDE // 2, 0, width - SIDE))
        y = int(np.clip(top + extent_y // 2 - SIDE // 2, 0, height - SIDE))
        support = labels[y:y + SIDE, x:x + SIDE] == label
        if support[:2].any() or support[-2:].any() or support[:, :2].any() or support[:, -2:].any():
            raise ValueError("Component requires a two-pixel observed context at the image boundary.")
        expanded = cv2.dilate(support.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        known = ~holes[y:y + SIDE, x:x + SIDE]
        ring = expanded & ~support & known & skin[y:y + SIDE, x:x + SIDE]
        if not ring.any():
            raise ValueError("No observed skin boundary for a donor group.")
        observed = visible[y:y + SIDE, x:x + SIDE]
        inputs, donors, offsets, corrections, scores = [], [], [], [], []
        for dx, dy in OFFSETS:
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
            raise ValueError("No fully observed skin donor in the frozen displacement set.")
        groups.append(DonorGroup((x, y), support, np.stack(inputs), np.stack(donors), offsets, corrections, np.asarray(scores)))
    return groups


def compose(source, groups, choices):
    if len(groups) != len(choices):
        raise ValueError("Exactly one candidate choice per component is required.")
    result = source.copy()
    for group, choice in zip(groups, choices):
        if not isinstance(choice, (int, np.integer)) or choice < 0 or choice >= len(group.donors):
            raise ValueError("Invalid donor index.")
        x, y = group.origin_xy
        view = result[y:y + SIDE, x:x + SIDE]
        view[group.support] = group.donors[choice][group.support]
    return result


def target_costs(source, group):
    """Training/diagnostic labels ONLY. Never pass these costs to source-only inference."""
    x, y = group.origin_xy
    reference = source[y:y + SIDE, x:x + SIDE].astype(np.float64)
    support = group.support
    costs = []
    for donor in group.donors:
        result = reference.copy()
        result[support] = donor[support]
        colour = np.abs(result[support] - reference[support]).mean()
        gradient = []
        for axis in (0, 1):
            area = (support[1:] | support[:-1]) if axis == 0 else (support[:, 1:] | support[:, :-1])
            gradient.append(np.abs(np.diff(result, axis=axis)[area] - np.diff(reference, axis=axis)[area]).mean())
        costs.append(colour + .2 * np.mean(gradient))
    return np.asarray(costs, dtype=np.float32)


def boundary_observations(reference, restored, holes):
    errors, jumps = [], []
    a, b = reference.astype(np.float64), restored.astype(np.float64)
    for axis in (0, 1):
        support = (holes[1:] ^ holes[:-1]) if axis == 0 else (holes[:, 1:] ^ holes[:, :-1])
        if support.any():
            predicted, original = np.diff(b, axis=axis)[support], np.diff(a, axis=axis)[support]
            errors.extend(np.abs(predicted - original).ravel())
            jumps.extend(np.abs(predicted).ravel())
    return {"boundary_error_rgb8": float(np.mean(errors)) if errors else None,
            "boundary_jump_rgb8": float(np.mean(jumps)) if jumps else None}
