"""Research sclera-support proposals from two neural masks and landmark exclusions.

No vessel detection or RGB correction. The proposed support is not a verified
sclera mask and must not be used by the production retouch pipeline yet.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from beautystudio.imaging import as_rgb8
from .eye_regions import eye_regions


@dataclass
class EyeSupport:
    opening: np.ndarray
    iris: np.ndarray
    candidate: np.ndarray
    protected: np.ndarray
    regions: list[dict]


def predict_eye_support(source, landmarks, opening_model, iris_model, context='pair', grayscale=False,
                        opening_threshold=.95, iris_threshold=.05, checkpoint=lambda: None, semantic_eye=None):
    if (not np.isfinite(opening_threshold) or not .5 <= opening_threshold < 1
            or not np.isfinite(iris_threshold) or not 0 < iris_threshold <= .5):
        raise ValueError('Invalid eye support probability thresholds.')
    if opening_model.kind != 'eyelid' or iris_model.kind != 'iris':
        raise ValueError('Eye opening and iris models are not interchangeable.')
    height, width = source.shape[:2]
    if semantic_eye is not None and (semantic_eye.shape != (height, width)
            or not np.isfinite(semantic_eye).all() or semantic_eye.min() < 0 or semantic_eye.max() > 1):
        raise ValueError('Semantic eye probability must match the source and lie in [0,1].')
    opening = np.zeros((height, width), np.float32)
    iris = np.zeros_like(opening)
    candidate = np.zeros((height, width), np.uint8)
    protected = np.zeros_like(candidate)
    records = []
    for region in eye_regions((height, width), landmarks, context):
        checkpoint()
        x0, y0, x1, y1 = region['bounds']
        area = np.s_[y0:y1, x0:x1]
        image = source[area]
        eye = cv2.resize(opening_model.probability(image, grayscale), (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        checkpoint()
        colored = cv2.resize(iris_model.probability(image, grayscale), (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        checkpoint()
        np.maximum(opening[area], eye, out=opening[area])
        np.maximum(iris[area], colored, out=iris[area])
        catchlights = cv2.dilate((as_rgb8(image).max(-1) >= 245).astype(np.uint8), np.ones((3, 3), np.uint8))
        exclusion = (region['protected_iris'] > 0) | (colored >= iris_threshold) | (catchlights > 0)
        support = (region['geometry_support'] > 0) & (eye >= opening_threshold) & ~exclusion
        np.maximum(candidate[area], support.astype(np.uint8) * 255, out=candidate[area])
        np.maximum(protected[area], exclusion.astype(np.uint8) * 255, out=protected[area])
        records.append({'face_index': region['face_index'], 'sides': region['sides'], 'bounds': region['bounds'],
                        'candidate_pixels': int(support.sum()), 'protected_pixels': int(exclusion.sum())})
    # Overlapping faces/crops may only add exclusions, never re-enable them.
    if semantic_eye is not None:
        protected[semantic_eye < .95] = 255
    candidate[protected > 0] = 0
    for row in records:
        x0, y0, x1, y1 = row['bounds']
        area = np.s_[y0:y1, x0:x1]
        row['candidate_pixels'] = int((candidate[area] > 0).sum())
        row['protected_pixels'] = int((protected[area] > 0).sum())
    return EyeSupport(opening, iris, candidate, protected, records)
