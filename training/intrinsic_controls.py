"""Known photometric interventions, not professional retouch or intrinsic ground truth."""
import cv2
import numpy as np


def srgb_to_linear(image):
    image = np.asarray(image, dtype=np.float32)
    return np.where(image <= .04045, image / 12.92, ((image + .055) / 1.055) ** 2.4)


def linear_to_srgb(image):
    image = np.maximum(np.asarray(image, dtype=np.float32), 0)
    return np.where(image <= .0031308, image * 12.92, 1.055 * image ** (1 / 2.4) - .055)


def control_field(mask, variant):
    if mask.dtype != np.bool_ or mask.ndim != 2 or not mask.any():
        raise ValueError('Expected a nonempty binary skin mask.')
    if variant not in ('identity', 'neutral-shadow', 'red-chroma'):
        raise ValueError('Unknown intrinsic control.')
    h, w = mask.shape
    yy, xx = np.mgrid[:h, :w]
    interior = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    eligible = mask & (xx < .5 * w) & (yy > .4 * h) & (yy < .8 * h)
    if not eligible.any():
        raise ValueError('No eligible cheek region for the fixed intervention.')
    cy, cx = np.unravel_index(np.argmax(np.where(eligible, interior, -1)), mask.shape)
    radius = .14 * min(h, w)
    distance = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / radius
    # Compact analytic field and mask-edge taper; no RGB image blur.
    alpha = np.maximum(1 - distance ** 2, 0) ** 2 * np.minimum(interior / 12, 1)
    gains = {'identity': (0, 0, 0), 'neutral-shadow': (-.5, -.5, -.5),
             'red-chroma': (.12, -.10, -.04)}[variant]
    return (alpha[..., None] * np.array(gains)).astype(np.float32)


def intervene(image, field):
    if (image.dtype != np.float32 or image.ndim != 3 or image.shape[-1] != 3
            or field.shape != image.shape or not np.isfinite(image).all()
            or not np.isfinite(field).all() or image.min() < 0 or image.max() > 1):
        raise ValueError('Expected aligned finite float32 RGB and log2 gain.')
    return np.clip(linear_to_srgb(srgb_to_linear(image) * np.exp2(field)), 0, 1)


def response_metrics(baseline, changed, expected, mask, variant):
    if baseline.shape != changed.shape or baseline.shape != (3, *expected.shape):
        raise ValueError('Expected three aligned linear RGB components.')
    region = np.max(np.abs(expected), axis=-1) > .02
    reference = mask & (np.max(np.abs(expected), axis=-1) == 0)
    if not region.any() or reference.sum() < 100:
        raise ValueError('Insufficient control/reference pixels.')
    responses = []
    offsets = []
    for before, after in zip(baseline, changed):
        delta = np.log2(np.maximum(after, 1e-4)) - np.log2(np.maximum(before, 1e-4))
        offset = np.median(delta[reference], axis=0)
        offsets.append(offset.tolist())
        responses.append(delta - offset)
    target_index = {'neutral-shadow': 1, 'red-chroma': 0}[variant]
    other_index = 1 - target_index
    denominator = float(np.abs(expected[region]).mean())
    target_error = float(np.abs(responses[target_index][region] - expected[region]).mean())
    target_size = float(np.abs(responses[target_index][region]).mean())
    other_size = float(np.abs(responses[other_index][region]).mean())
    projection = float(np.sum(responses[target_index][region] * expected[region]) /
                       np.sum(expected[region] ** 2))
    return {'region_pixels': int(region.sum()), 'reference_pixels': int(reference.sum()),
            'expected_mean_abs_log2_gain': denominator,
            'target_relative_mae': target_error / denominator,
            'target_projection': projection,
            'other_component_relative_response': other_size / denominator,
            'target_mean_abs_response': target_size, 'gauge_offsets_log2': offsets,
            'passes_diagnostic': bool(target_error / denominator <= .5 and
                                      .5 <= projection <= 1.5 and other_size / denominator <= .5)}


def reconstruction_metrics(image, components):
    """Allow the author's two scale-ambiguous outputs a nonnegative scalar each."""
    target = srgb_to_linear(image)
    a, s, r = components
    first = (a * s).reshape(-1).astype(np.float64)
    second = r.reshape(-1).astype(np.float64)
    y = target.reshape(-1).astype(np.float64)
    # Only two variables: solve the interior and both nonnegative boundaries.
    gram = np.array([[first @ first, first @ second], [first @ second, second @ second]])
    rhs = np.array([first @ y, second @ y])
    solution = np.linalg.lstsq(gram, rhs, rcond=None)[0]
    candidates = [np.zeros(2), np.array([max(rhs[0] / max(gram[0, 0], 1e-12), 0), 0]),
                  np.array([0, max(rhs[1] / max(gram[1, 1], 1e-12), 0)])]
    if np.all(solution >= 0):
        candidates.append(solution)
    scales = min(candidates, key=lambda x: float(x @ gram @ x - 2 * x @ rhs))
    reconstructed = a * s * scales[0] + r * scales[1]
    return {'raw_linear_mae': float(np.abs(a * s + r - target).mean()),
            'fitted_linear_mae': float(np.abs(reconstructed - target).mean()),
            'fitted_shading_scale': float(scales[0]), 'fitted_residual_scale': float(scales[1])}, reconstructed
