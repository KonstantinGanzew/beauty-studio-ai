"""Neural landmark geometry for research eye crops, not a sclera ground truth."""
import cv2
import numpy as np

EYE_LOOPS = {
    'right': (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246),
    'left': (263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466),
}
IRIS_POINTS = {'right': (468, 469, 470, 471, 472), 'left': (473, 474, 475, 476, 477)}


def eye_regions(shape, landmarks, context='pair'):
    if context not in ('pair', 'single') or len(shape) != 2 or min(shape) < 1:
        raise ValueError('Invalid eye crop geometry request.')
    height, width = shape
    result = []
    for face_index, face in enumerate(landmarks):
        if face.shape != (478, 2) or not np.isfinite(face).all():
            continue
        points = face * [width, height]
        if (np.abs(points) > max(shape) * 4).any():
            continue
        eyes = []
        for side, indexes in EYE_LOOPS.items():
            polygon = points[list(indexes)]
            span = float(np.linalg.norm(polygon[0] - polygon[8]))
            area = float(abs(cv2.contourArea(polygon.astype(np.float32))))
            iris = points[list(IRIS_POINTS[side])]
            radius = float(np.linalg.norm(iris[1:] - iris[0], axis=1).max())
            if span < 32 or area < span * span * .025 or not span * .08 <= radius <= span * .4:
                continue
            if cv2.pointPolygonTest(polygon.astype(np.float32), tuple(iris[0]), False) < 0:
                continue
            eyes.append({'side': side, 'polygon': polygon, 'iris': iris[0], 'radius': radius, 'width': span})
        groups = [eyes] if context == 'pair' and len(eyes) == 2 else [[eye] for eye in eyes] if context == 'single' else []
        for group in groups:
            polygon = np.concatenate([eye['polygon'] for eye in group])
            low, high = polygon.min(0), polygon.max(0)
            center = (low + high) / 2
            crop_width = float(max(high[0] - low[0], max(eye['width'] for eye in group))) * (1.3 if context == 'pair' else 1.6)
            crop_height = crop_width * (9 / 16 if context == 'pair' else 1)
            raw_low, raw_high = center - [crop_width / 2, crop_height / 2], center + [crop_width / 2, crop_height / 2]
            x0, y0 = np.floor(np.maximum(raw_low, 0)).astype(int)
            x1, y1 = np.ceil(np.minimum(raw_high, [width, height])).astype(int)
            if x1 - x0 < 32 or y1 - y0 < 24:
                continue
            support = np.zeros((y1 - y0, x1 - x0), np.uint8)
            protected = np.zeros_like(support)
            for eye in group:
                native = np.rint(eye['polygon'] - [x0, y0]).astype(np.int32)
                interior = np.zeros_like(support)
                cv2.fillPoly(interior, [native], 255)
                border = max(1, int(np.ceil(eye['width'] * .025)))
                interior = cv2.erode(interior, np.ones((border * 2 + 1, border * 2 + 1), np.uint8),
                                     borderType=cv2.BORDER_CONSTANT, borderValue=0)
                np.maximum(support, interior, out=support)
                iris_center = tuple(np.rint(eye['iris'] - [x0, y0]).astype(int))
                radius = int(np.ceil(eye['radius'] + max(2, eye['width'] * .04)))
                cv2.circle(protected, iris_center, radius, 255, -1)
            support[protected > 0] = 0
            result.append({'face_index': face_index, 'sides': [eye['side'] for eye in group],
                           'bounds': (int(x0), int(y0), int(x1), int(y1)),
                           'geometry_support': support, 'protected_iris': protected})
    return result
