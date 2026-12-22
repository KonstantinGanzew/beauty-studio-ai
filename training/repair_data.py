"""Reproducible missing-pixel masks on real native RGB, not professional retouch labels."""
import cv2
import numpy as np


def interior(skin, border=16):
    if skin.dtype != np.bool_ or skin.ndim != 2 or min(skin.shape) < 64:
        raise ValueError("Binary native skin mask of at least 64 pixels required.")
    valid = cv2.erode(skin.astype(np.uint8), np.ones((27, 27), np.uint8),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    valid[:border] = valid[-border:] = False
    valid[:, :border] = valid[:, -border:] = False
    return valid


def make_holes(skin, rng, radius=None, centers=None, count=3):
    valid = interior(skin)
    holes = np.zeros_like(skin)
    yy, xx = np.ogrid[:skin.shape[0], :skin.shape[1]]
    radii = []
    chosen = []
    for index in range(count):
        size = int(rng.integers(3, 13)) if radius is None else radius
        if size not in range(3, 13):
            raise ValueError("Missing-pixel radius must be 3..12 native pixels.")
        if centers is None:
            candidates = np.argwhere(valid)
            if not len(candidates):
                break
            y, x = (int(value) for value in candidates[int(rng.integers(len(candidates)))])
        else:
            x, y = centers[index]
            if not valid[y, x]:
                raise ValueError("Frozen hole center is outside valid skin.")
        circle = (xx - x) ** 2 + (yy - y) ** 2 <= size ** 2
        holes |= circle
        valid[(xx - x) ** 2 + (yy - y) ** 2 <= 36 ** 2] = False
        chosen.append([x, y])
        radii.append(size)
    if not holes.any() or np.any(holes & ~skin):
        raise ValueError("No valid missing-pixel supervision in this patch.")
    return holes, {"centers_xy": chosen, "radii": radii}


def sample_patch(image, skin, rng, size=128):
    valid = interior(skin, border=size // 2)
    centers = np.argwhere(valid)
    if not len(centers):
        raise ValueError("No interior point for native training patch.")
    y, x = centers[int(rng.integers(len(centers)))]
    y, x = int(y - size // 2), int(x - size // 2)
    target = image[y:y + size, x:x + size].copy()
    area = skin[y:y + size, x:x + size].copy()
    if rng.random() < .5:
        target, area = target[:, ::-1].copy(), area[:, ::-1].copy()
    turns = int(rng.integers(4))
    target, area = np.rot90(target, turns).copy(), np.rot90(area, turns).copy()
    holes, _ = make_holes(area, rng)
    return target, holes
