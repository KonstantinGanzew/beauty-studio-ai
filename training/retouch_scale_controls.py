"""Known artificial blemishes at fixed centers and two native sizes, not real labels."""
import cv2
import numpy as np


def scaled_spots(target, skin, variant, scale, seed, count=6):
    if (target.dtype != np.uint8 or target.ndim != 3 or target.shape[2] != 3
            or skin.dtype != np.bool_ or skin.shape != target.shape[:2]
            or variant not in ('identity', 'red_spots', 'bright_core') or scale not in (1, 3) or count != 6):
        raise ValueError('Expected aligned RGB8/skin and the declared six-spot, scale 1 or 3 control.')
    if variant == 'identity':
        return target.copy(), np.zeros(skin.shape, bool), []
    rng = np.random.default_rng(seed)
    # Use the larger clearance for both sizes so source and seed select the same
    # six locations. This separates scale effects from changes in location.
    positions = np.argwhere(cv2.distanceTransform(skin.astype(np.uint8), cv2.DIST_L2, 5) > 36)
    rng.shuffle(positions)
    centers = []
    for point in positions:
        if all(np.linalg.norm(point-other) >= 75 for other in centers):
            centers.append(point)
        if len(centers) == count:
            break
    if len(centers) != count:
        raise ValueError('Insufficient interior skin for six scale-controlled spots.')
    output = target.copy()
    records = []
    for cy, cx in centers:
        radius = float(rng.uniform(2.2, 3.8))*scale
        amplitude = float(rng.uniform(.45, .70))
        span = int(np.ceil(3*radius))
        left, top = max(0, cx-span), max(0, cy-span)
        right, bottom = min(target.shape[1], cx+span+1), min(target.shape[0], cy+span+1)
        yy, xx = np.mgrid[top:bottom, left:right]
        distance = (yy-cy)**2+(xx-cx)**2
        allowed = skin[top:bottom, left:right]
        alpha = np.exp(-distance/(2*radius**2))*(distance <= (3*radius)**2)*allowed*amplitude
        patch = output[top:bottom, left:right].astype(np.float64)
        patch *= 1-alpha[..., None]*np.array([.05, .50, .40])
        patch[..., 0] += 255*.03*alpha
        if variant == 'bright_core':
            core = .8*np.exp(-distance/(2*(radius*.45)**2))*(distance <= radius**2)*allowed
            patch = patch*(1-core[..., None])+np.array([240., 232., 220.])*core[..., None]
        output[top:bottom, left:right] = np.rint(patch).clip(0, 255).astype(np.uint8)
        records.append({'center_xy': [int(cx), int(cy)], 'radius': radius, 'amplitude': amplitude})
    output[~skin] = target[~skin]
    return output, np.any(output != target, axis=2), records


def gradient_error(result, target, allowed):
    error = result.astype(np.float32)-target.astype(np.float32)
    horizontal = np.abs(np.diff(error, axis=1))[allowed[:, 1:] & allowed[:, :-1]]
    vertical = np.abs(np.diff(error, axis=0))[allowed[1:] & allowed[:-1]]
    count = horizontal.size+vertical.size
    return float((horizontal.astype(np.float64).sum()+vertical.astype(np.float64).sum())/max(1, count))
