"""Research-only crop candidate; not used by the panel. Cropped context can lose facial skin."""
from dataclasses import dataclass

import cv2
import numpy as np

from beautystudio.face_parser import FaceParser
from beautystudio.faces import FaceEngine


@dataclass
class DetailedSkin:
    probability: np.ndarray
    landmarks: list
    report: dict


def face_boxes(shape, landmarks):
    height, width = shape
    boxes = []
    for index, face in enumerate(landmarks):
        if face.shape != (478, 2) or not np.isfinite(face).all():
            continue
        points = face * [width, height]
        low, high = points.min(0), points.max(0)
        extent = high - low
        if (min(extent) < 8 or extent[0] > width * 2 or extent[1] > height * 2
                or (np.abs(points) > max(shape) * 4).any()):
            continue
        center = (low + high) / 2
        half = max(extent) * .75
        x0, y0 = np.floor(np.maximum(center - half, 0)).astype(int)
        x1, y1 = np.ceil(np.minimum(center + half, [width, height])).astype(int)
        if x1 > x0 and y1 > y0:
            boxes.append({'index': index, 'bounds': [int(x0), int(y0), int(x1), int(y1)],
                          'area': float(np.prod(extent))})
    return sorted(boxes, key=lambda row: (-row['area'], row['index']))


class SkinDetailEngine:
    def __init__(self, parser: FaceParser, faces: FaceEngine):
        self.parser, self.faces = parser, faces

    def refine(self, source, probability, checkpoint=lambda: None, landmarks=None):
        if (probability.shape != source.shape[:2] or not np.isfinite(probability).all()
                or probability.min() < 0 or probability.max() > 1):
            raise ValueError('Invalid base skin probability.')
        checkpoint()
        detected = self.faces.landmarks(source, checkpoint) if landmarks is None else landmarks
        result = probability.astype(np.float32, copy=True)
        ownership = np.zeros(source.shape[:2], np.uint8)
        records = []
        for box in face_boxes(source.shape[:2], detected):
            checkpoint()
            x0, y0, x1, y1 = box['bounds']
            crop = source[y0:y1, x0:x1]
            predicted = self.parser.probabilities(crop)[..., 1]
            h, w = crop.shape[:2]
            predicted = cv2.resize(predicted, (w, h), interpolation=cv2.INTER_LINEAR)
            # Only probabilities are mixed. A narrow edge transition avoids a rectangular seam.
            band = max(1., min(h, w) * .03)
            xx = np.minimum(np.arange(w) + .5, w - np.arange(w) - .5)
            yy = np.minimum(np.arange(h) + .5, h - np.arange(h) - .5)
            alpha = np.minimum(np.minimum(xx[None], yy[:, None]) / band, 1).astype(np.float32)
            weight = np.rint(alpha * 255).astype(np.uint8)
            owned = ownership[y0:y1, x0:x1]
            replace = weight > owned  # Larger face wins ties; no repeated averaging of overlaps.
            patch = result[y0:y1, x0:x1]
            mixed = probability[y0:y1, x0:x1] * (1 - alpha) + predicted * alpha
            patch[replace] = mixed[replace]
            owned[replace] = weight[replace]
            records.append({**box, 'updated_pixels': int(replace.sum())})
        checkpoint()
        return DetailedSkin(result, detected, {
            'enabled': True, 'refined_faces': len(records), 'regions': records,
            'search_windows': self.faces.search_windows, 'raw_candidates': self.faces.raw_candidates,
            'search_limited': self.faces.search_limited, 'at_capacity': len(detected) >= 8,
            'providers': self.parser.session.get_providers(), 'fallback': self.parser.fallback,
            'model_sha256': self.parser.card['sha256'], 'transition_fraction': .03,
            'outside_face_crops_unchanged': True,
        })
