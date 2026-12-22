"""Experimental bounded Dodge & Burn from neural shading and learned face geometry."""
import cv2
import numpy as np

from beautystudio.faces import rasterize_features
from beautystudio.imaging import sample_max
from beautystudio.photometric import LUMA, render_rgb, srgb_to_linear
from beautystudio.volumes import mesh_triangles, rasterize_normals

MAX_EV = .25
RESIDUAL_GAIN = .5
FIELD_GRID = 32


def geometry(source, faces):
    height, width = source.shape[:2]
    detected = faces.landmarks3d(source)
    if len(detected) != 1 or detected[0].shape != (478, 3) or not np.isfinite(detected[0]).all():
        raise ValueError('This research candidate requires exactly one valid face.')
    face = detected[0]
    points = face[:468] * [width, height, width]
    span = np.ptp(points[:, :2], axis=0)
    axis = points[454] - points[234]
    yaw = float(np.degrees(np.arctan2(abs(axis[2]), np.linalg.norm(axis[:2]))))
    if min(span) < 128 or yaw > 45 or max(span) / min(span) > 2.5:
        raise ValueError('Face too small or pose outside the research contract.')
    coarse, surface = rasterize_normals(points, mesh_triangles(), (0, 0, width, height), 384)
    normals = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_LINEAR)
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-8)
    surface = cv2.resize(surface.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
    protected = rasterize_features((height, width), [face[:, :2]], .015).mask > 0
    return normals, surface, protected, {'face_span_xy': span.tolist(), 'approximate_yaw_degrees': yaw}


def lighting_basis(normals):
    x, y, z = np.moveaxis(normals, -1, 0)
    return np.stack((x, y, z, x*y, x*z, y*z, x*x-y*y, 3*z*z-1), axis=-1)


def fit_shading(shading, normals, editable, method='adaptive'):
    """Robust low-order log-shading fit; this is not calibrated physical illumination."""
    if (shading.ndim != 3 or shading.shape[-1] != 3 or normals.shape != shading.shape
            or editable.shape != shading.shape[:2] or editable.dtype != np.bool_
            or not np.isfinite(shading).all() or shading.min() < 0 or shading.max() > 1
            or not np.isfinite(normals).all() or method not in ('fixed', 'adaptive')):
        raise ValueError('Expected aligned neural shading, normals and binary editable mask.')
    lengths = np.linalg.norm(normals[editable], axis=-1)
    if np.any((lengths < .9) | (lengths > 1.1)):
        raise ValueError('Editable face normals must be approximately unit length.')
    luminance = shading @ LUMA
    valid = editable & (luminance > .02) & (luminance < .98)
    positions = np.flatnonzero(valid)
    if len(positions) < 512:
        raise ValueError('Insufficient well-exposed neural shading for the robust fit.')
    positions = positions[::max(1, int(np.ceil(len(positions) / 8192)))]
    basis = lighting_basis(normals).astype(np.float64)
    selected = basis.reshape(-1, 8)[positions]
    center, scale = selected.mean(0), np.maximum(selected.std(0), 1e-6)
    design = np.column_stack((np.ones(len(positions)), (selected-center)/scale))
    target = np.log2(np.maximum(luminance.reshape(-1)[positions], 1e-4)).astype(np.float64)
    weights = np.ones(len(positions))
    penalty = np.diag([0] + [.001]*8) * len(positions)
    for _ in range(8):
        coefficients = np.linalg.solve(design.T @ (design*weights[:, None]) + penalty,
                                       design.T @ (target*weights))
        residual = target - design @ coefficients
        weights = np.minimum(1, .12 / np.maximum(np.abs(residual), 1e-8))
    prediction = ((basis-center)/scale) @ coefficients[1:] + coefficients[0]
    residual = np.log2(np.maximum(luminance, 1e-4)) - prediction
    residual -= np.median(residual[valid])
    mad = float(1.4826 * np.median(np.abs(residual[valid])))
    threshold = .12 if method == 'fixed' else max(.12, 2.5*mad)
    correction = -np.sign(residual) * np.maximum(np.abs(residual)-threshold, 0) * RESIDUAL_GAIN
    correction = np.clip(correction, -MAX_EV, MAX_EV).astype(np.float32)
    # Average the correction field, never the RGB image or its texture.
    weight = valid.astype(np.float32)
    coarse_weight = cv2.resize(weight, (FIELD_GRID, FIELD_GRID), interpolation=cv2.INTER_AREA)
    coarse = cv2.resize(correction*weight, (FIELD_GRID, FIELD_GRID), interpolation=cv2.INTER_AREA)
    coarse /= np.maximum(coarse_weight, 1e-6)
    field = cv2.resize(coarse, (editable.shape[1], editable.shape[0]), interpolation=cv2.INTER_LINEAR)
    taper = np.clip(cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 5)/12, 0, 1)
    field = (np.clip(field, -MAX_EV, MAX_EV)*taper).astype(np.float32)
    field[~valid] = 0
    return field[..., None], valid, {
        'method': method, 'fit_samples': len(positions), 'residual_mad_ev': mad,
        'dead_zone_ev': threshold, 'field_grid': FIELD_GRID, 'max_ev_limit': MAX_EV,
        'residual_gain': RESIDUAL_GAIN, 'max_abs_applied_ev': float(np.abs(field).max()),
        'candidate_pixels_before_field_regularization': int((valid & (np.abs(residual) > threshold)).sum()),
        'basis_coefficients': coefficients.tolist(), 'basis_center': center.tolist(),
        'basis_scale': scale.tolist(), 'fit_is_quality_score': False}


def predict(source, components, mask, faces, method='adaptive', strength=1.):
    maximum = sample_max(source)
    if (components.shape != (3, *source.shape) or not np.isfinite(components).all()
            or components.min() < 0 or components.max() > 1 or mask.shape != source.shape[:2]
            or mask.dtype != np.bool_):
        raise ValueError('Expected aligned intrinsic components and skin mask.')
    normals, surface, protected, face_report = geometry(source, faces)
    linear = srgb_to_linear(source.astype(np.float32)/maximum)
    editable = (mask & surface & ~protected & (linear @ LUMA > .01)
                & (source.max(-1) < maximum*.98))
    fields, valid, statistics = fit_shading(components[1], normals, editable, method)
    result = render_rgb(source, fields, 'dodge_burn', valid, protected, strength)
    return result, fields, valid, protected, {**statistics, **face_report, 'strength': strength,
        'appearance_preservation_expert_verified': False, 'production_enabled': False}
