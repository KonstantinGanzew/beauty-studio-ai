"""Experimental portrait-volume fields from learned face geometry and fitted lighting.

MediaPipe predicts approximate relative 3D geometry. Lighting is a robust,
first-order log-luminance fit, not a separately trained illumination model or a
physical albedo decomposition. No image texture is smoothed or replaced.
"""
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from .faces import rasterize_features
from .imaging import as_rgb8
from .photometric import LUMA, srgb_to_linear

ANALYSIS_SIZE = 384
MAX_EV = .25
CONTRAST_GAIN = .3


@dataclass
class VolumePrediction:
    fields: np.ndarray
    mask: np.ndarray
    protected: np.ndarray
    report: dict


@lru_cache(maxsize=1)
def mesh_triangles():
    from mediapipe.tasks.python.vision.face_landmarker import FaceLandmarksConnections
    edges = FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION
    triangles = []
    for offset in range(0, len(edges), 3):
        block = edges[offset:offset + 3]
        vertices = sorted({index for edge in block for index in (edge.start, edge.end)})
        links = {tuple(sorted((edge.start, edge.end))) for edge in block}
        if len(vertices) != 3 or len(links) != 3:
            raise ValueError('Unsupported MediaPipe mesh topology.')
        triangles.append(vertices)
    result = np.asarray(triangles, np.int32)
    if result.shape != (852, 3) or result.min() < 0 or result.max() != 467:
        raise ValueError('Expected the pinned 468-vertex face mesh, without iris triangles.')
    result.setflags(write=False)
    return result


def vertex_normals(points, triangles):
    points = np.asarray(points, np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('Expected finite 3D geometry.')
    normals = np.zeros_like(points)
    vertices = points[triangles]
    cross = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    # Image axes: x right, y down, depth away from camera. Visible normals face -z.
    cross *= np.where(cross[:, 2:3] > 0, -1, 1)
    for column in range(3):
        np.add.at(normals, triangles[:, column], cross)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return normals


def rasterize_normals(points, triangles, bounds, size=ANALYSIS_SIZE):
    """Interpolate learned geometry on an analysis grid, with a near-depth buffer."""
    left, top, right, bottom = bounds
    if right <= left or bottom <= top or not 32 <= size <= 512:
        raise ValueError('Invalid geometry raster dimensions.')
    normal = vertex_normals(points, triangles)
    screen = points.copy()
    screen[:, :2] = (screen[:, :2] - [left, top]) * [size / (right - left), size / (bottom - top)]
    output = np.zeros((size, size, 3), np.float32)
    depth = np.full((size, size), np.inf, np.float32)
    for triangle in triangles:
        vertices = screen[triangle]
        x0, y0 = np.clip(np.floor(vertices[:, :2].min(0)).astype(int), 0, size)
        x1, y1 = np.clip(np.ceil(vertices[:, :2].max(0)).astype(int), 0, size)
        if x1 <= x0 or y1 <= y0:
            continue
        a, b, c = vertices
        denominator = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(denominator) < 1e-8:
            continue
        xx, yy = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
        w0 = ((b[1] - c[1]) * (xx - c[0]) + (c[0] - b[0]) * (yy - c[1])) / denominator
        w1 = ((c[1] - a[1]) * (xx - c[0]) + (a[0] - c[0]) * (yy - c[1])) / denominator
        weights = np.stack((w0, w1, 1 - w0 - w1), axis=-1)
        z = weights @ vertices[:, 2]
        area = np.s_[y0:y1, x0:x1]
        keep = (weights.min(axis=-1) >= -1e-6) & (z < depth[area])
        depth[area][keep] = z[keep]
        interpolated = weights @ normal[triangle]
        interpolated /= np.maximum(np.linalg.norm(interpolated, axis=-1, keepdims=True), 1e-8)
        output[area][keep] = interpolated[keep]
    return output, np.isfinite(depth)


def fit_lighting(normals, luminance, editable):
    """Bounded robust regression; fit statistics do not certify beauty quality."""
    if (normals.shape != (*luminance.shape, 3) or editable.shape != luminance.shape
            or editable.dtype != np.bool_ or not np.isfinite(normals).all()
            or not np.isfinite(luminance).all() or luminance.min() < 0 or luminance.max() > 1):
        raise ValueError('Invalid lighting analysis arrays.')
    valid = editable & (luminance > .01) & (luminance < .96)
    ys, xs = np.where(valid)
    if len(ys) < 512:
        raise ValueError('Insufficient editable skin for lighting analysis.')
    stride = max(1, int(np.ceil(len(ys) / 4096)))
    ys, xs = ys[::stride], xs[::stride]
    design = np.column_stack((np.ones(len(ys)), normals[ys, xs])).astype(np.float64)
    target = np.log2(luminance[ys, xs]).astype(np.float64)
    condition = float(np.linalg.cond(design))
    if not np.isfinite(condition) or condition > 500:
        raise ValueError('Face normals do not support a stable lighting fit.')
    weights = np.ones(len(target))
    penalty = np.diag([0, .0001, .0001, .0001]) * len(target)
    for _ in range(6):
        coefficients = np.linalg.solve(design.T @ (design * weights[:, None]) + penalty,
                                       design.T @ (weights * target))
        residual = target - design @ coefficients
        deviation = 1.4826 * np.median(np.abs(residual - np.median(residual)))
        weights = np.minimum(1, max(.12, 1.5 * deviation) / np.maximum(np.abs(residual), 1e-8))
    predicted = design @ coefficients
    error = float(np.sum(weights * (target - predicted) ** 2))
    variation = float(np.sum(weights * (target - np.average(target, weights=weights)) ** 2))
    r_squared = 1 - error / max(variation, 1e-12)
    span = float(np.quantile(predicted, .9) - np.quantile(predicted, .1))
    if r_squared < .2 or span < .08 or np.linalg.norm(coefficients[1:]) > 4:
        raise ValueError('Lighting is too weak, inconsistent or uncertain for volume enhancement.')
    field = normals @ coefficients[1:] + coefficients[0] - float(np.median(predicted))
    field = np.clip(field * CONTRAST_GAIN, -MAX_EV, MAX_EV).astype(np.float32)
    field[~editable] = 0
    return field, {'fit_samples': len(target), 'weighted_r_squared': float(r_squared),
                   'predicted_p90_p10_stops': span, 'condition_number': condition,
                   'center_log2_luminance': float(np.median(predicted)),
                   'coefficients': coefficients.tolist(), 'fit_is_quality_score': False}


class PortraitVolumeEngine:
    def __init__(self, faces, skin):
        self.faces, self.skin = faces, skin

    def predict(self, source, threshold=.55, margin=.015, checkpoint=lambda: None):
        shape = source.shape[:2]
        if (source.dtype not in (np.uint8, np.uint16) or source.ndim != 3 or source.shape[-1] != 3
                or min(shape) < 1 or shape[0] * shape[1] > 60_000_000
                or not np.isfinite(threshold) or not .1 <= threshold <= .95):
            raise ValueError('Expected RGB8/16 <=60 MP and a valid skin threshold.')
        checkpoint()
        detected = self.faces.landmarks3d(source, checkpoint)
        valid = [face for face in detected if face.shape == (478, 3) and np.isfinite(face).all()]
        protection = rasterize_features(shape, [face[:, :2] for face in valid], margin)
        confidence = self.skin.predict(source, 'face')
        if confidence.shape != shape or not np.isfinite(confidence).all() or confidence.min() < 0 or confidence.max() > 1:
            raise ValueError('Invalid neural skin confidence.')
        confidence[protection.mask > 0] = 0
        confidence[confidence < threshold] = 0
        total, fields, coverage = (np.zeros(shape, np.float32) for _ in range(3))
        records, rejected = [], []
        triangles = mesh_triangles()
        for index, face in enumerate(valid):
            checkpoint()
            points = face[:468] * [shape[1], shape[0], shape[1]]
            low, high = points[:, :2].min(0), points[:, :2].max(0)
            span = high - low
            cheek_axis = points[454] - points[234]
            yaw = float(np.degrees(np.arctan2(abs(cheek_axis[2]), np.linalg.norm(cheek_axis[:2]))))
            if min(span) < 128 or max(span) > 16000 or max(span) / max(min(span), 1) > 2.5 or yaw > 45:
                rejected.append({'index': index, 'reason': 'Face too small, extreme pose or invalid extent.'})
                continue
            low = np.maximum(np.floor(low - span * .03), 0).astype(int)
            high = np.minimum(np.ceil(high + span * .03), [shape[1], shape[0]]).astype(int)
            left, top, right, bottom = (*low, *high)
            if right <= left or bottom <= top:
                rejected.append({'index': index, 'reason': 'Face outside the photograph.'})
                continue
            bounds = [int(value) for value in (left, top, right, bottom)]
            left, top, right, bottom = bounds
            normals, surface = rasterize_normals(points, triangles, bounds)
            area = np.s_[top:bottom, left:right]
            analysis = cv2.resize(as_rgb8(source[area]), (ANALYSIS_SIZE, ANALYSIS_SIZE), interpolation=cv2.INTER_AREA)
            skin = cv2.resize(confidence[area], (ANALYSIS_SIZE, ANALYSIS_SIZE), interpolation=cv2.INTER_NEAREST)
            luminance = (srgb_to_linear(analysis.astype(np.float32) / 255) * LUMA).sum(-1)
            editable = surface & (skin >= threshold) & (analysis.max(-1) < .98 * 255) & (luminance > .01)
            try:
                coarse, statistics = fit_lighting(normals, luminance, editable)
            except ValueError as error:
                rejected.append({'index': index, 'reason': str(error)})
                continue
            # Keep the continuous geometric field through protected/occluded regions;
            # the native mask below excludes them. Zero padding would create dark seams.
            coefficients = np.asarray(statistics['coefficients'])
            center = statistics['center_log2_luminance']
            coarse = np.clip((normals @ coefficients[1:] + coefficients[0] - center) * CONTRAST_GAIN,
                             -MAX_EV, MAX_EV).astype(np.float32)
            taper = np.clip(cv2.distanceTransform(surface.astype(np.uint8), cv2.DIST_L2, 5)
                            / (ANALYSIS_SIZE * .04), 0, 1)
            height, width = bottom - top, right - left
            xs = (np.arange(width, dtype=np.float32) + .5) * ANALYSIS_SIZE / width - .5
            for offset in range(0, height, 128):
                checkpoint()
                ys = (np.arange(offset, min(offset + 128, height), dtype=np.float32) + .5) * ANALYSIS_SIZE / height - .5
                mx, my = np.meshgrid(xs, ys)
                dense = cv2.remap(coarse, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                weight = cv2.remap(taper, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                band = np.s_[top + offset:top + offset + len(ys), left:right]
                fields[band] += dense * weight
                total[band] += weight
                np.maximum(coverage[band], weight, out=coverage[band])
            records.append({'index': index, 'bounds_xyxy': bounds, 'approximate_yaw_degrees': yaw, **statistics})
        if not records:
            raise ValueError('Не найдено достаточно крупного лица с подходящей геометрией и светотеневым рисунком. Коррекция не создана.')
        mask = np.zeros(shape, np.uint8)
        maximum = np.iinfo(source.dtype).max
        for y in range(0, shape[0], 128):
            checkpoint()
            band = np.s_[y:y + 128]
            fields[band] /= np.maximum(total[band], 1e-8)
            linear = srgb_to_linear(source[band].astype(np.float32) / maximum)
            safe = ((source[band].max(-1) < maximum * .98) & ((linear * LUMA).sum(-1) > .01))
            mask[band] = np.rint(confidence[band] * coverage[band] * safe * 255).astype(np.uint8)
            fields[band][mask[band] == 0] = 0
        if not mask.any():
            raise ValueError('После защиты и проверки экспозиции области для объёма не осталось.')
        report = {'protocol': 'neural-geometry-volume-v1', 'experimental': True, 'professional_quality_evaluated': False,
                  'detected_faces': len(detected), 'accepted_faces': len(records), 'regions': records, 'rejected': rejected,
                  'provider': 'MediaPipe CPU + robust lighting fit', 'analysis_size': ANALYSIS_SIZE,
                  'maximum_field_stops': MAX_EV, 'contrast_gain': CONTRAST_GAIN,
                  'source_resampled_for_rendering': False, 'geometry_warped': False, 'body_supported': False,
                  'search_windows': self.faces.search_windows, 'search_limited': self.faces.search_limited,
                  'at_capacity': len(detected) >= 8,
                  'limitations': ['Relative neural depth is not a calibrated 3D scan.',
                                  'Skin reflectance, makeup and illumination are not uniquely separated.',
                                  'The fit reinforces existing estimated shading; it is not a trained beauty-lighting target.']}
        return VolumePrediction(fields[..., None], mask, protection.mask, report)
