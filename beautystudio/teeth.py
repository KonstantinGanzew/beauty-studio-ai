"""Neural tooth masks confined to landmark mouth geometry; no brightness-only detector."""
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from .face_parser import FaceParser
from .faces import FaceEngine, feature_indexes, rasterize_features

INNER_LIPS = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]


@dataclass
class TeethPrediction:
    probability: np.ndarray
    protected: np.ndarray
    report: dict


def face_regions(shape, landmarks):
    """Reject invalid geometry and explicitly skip a nearly closed central opening."""
    height, width = shape
    regions = []
    for index, face in enumerate(landmarks):
        if face.shape != (478, 2) or not np.isfinite(face).all():
            continue
        points = face * [width, height]
        low, high = points.min(0), points.max(0)
        size = high - low
        if (min(size) < 8 or size[0] > width * 2 or size[1] > height * 2
                or (np.abs(points) > max(width, height) * 4).any()):
            continue
        center = (high + low) * .5
        side = max(size) * 1.5
        x0, y0 = map(int, np.floor(np.maximum(center - side / 2, 0)))
        x1, y1 = map(int, np.ceil(np.minimum(center + side / 2, [width, height])))
        if x1 <= x0 or y1 <= y0:
            continue
        mouth_width = float(np.linalg.norm(points[78] - points[308]))
        gap = float(np.linalg.norm(points[13] - points[14]))
        polygon = np.rint(points[INNER_LIPS] - [x0, y0]).astype(np.int32)
        mouth = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(mouth, [polygon], 255)
        regions.append({"index": index, "bounds": (x0, y0, x1, y1), "mouth": mouth,
                        "mouth_width": mouth_width, "central_gap": gap,
                        "open": bool(mouth_width >= 6 and gap >= max(1., mouth_width * .02) and (mouth > 0).sum() >= 4)})
    return regions


class TeethEngine:
    def __init__(self, parser: FaceParser, faces: FaceEngine | None = None, owns_parser=True):
        self.parser = parser
        self.faces = faces if faces is not None else FaceEngine()
        self.owns_faces = faces is None
        self.owns_parser = owns_parser

    def predict(self, source, erosion=2, checkpoint: Callable[[], None] = lambda: None,
                landmarks=None, context="face"):
        if type(erosion) is not int or not 0 <= erosion <= 8:
            raise ValueError("Canonical tooth erosion must be an integer from 0 to 8.")
        if context not in ("face", "image"):
            raise ValueError("Parser context must be face or image.")
        checkpoint()
        height, width = source.shape[:2]
        detected = self.faces.landmarks(source, checkpoint) if landmarks is None else landmarks
        regions = face_regions((height, width), detected)
        indexes = feature_indexes()
        eye_indexes = {key: value for key, value in indexes.items() if key != "lips"}
        protection = rasterize_features((height, width), detected, .015, eye_indexes).mask
        probability = np.zeros((height, width), np.float32)
        records = []
        global_tooth = None
        for region in regions:
            checkpoint()
            x0, y0, x1, y1 = region["bounds"]
            area = np.s_[y0:y1, x0:x1]
            mouth = region["mouth"] > 0
            outer = np.zeros(mouth.shape, np.uint8)
            points = detected[region["index"]] * [width, height] - [x0, y0]
            cv2.fillConvexPoly(outer, cv2.convexHull(np.rint(points[indexes["lips"]]).astype(np.int32)), 255)
            protection[area][(outer > 0) & ~mouth] = 255
            record = {key: value for key, value in region.items() if key != "mouth"}
            if not region["open"]:
                record["status"] = "closed-or-too-small"
                records.append(record)
                continue
            if context == "face" or global_tooth is None:
                probabilities = self.parser.probabilities(source[area] if context == "face" else source)
                tooth = probabilities[..., 7].copy()
                support = (probabilities.argmax(-1) == 7).astype(np.uint8)
                if erosion:
                    support = cv2.erode(support, np.ones((erosion * 2 + 1, erosion * 2 + 1), np.uint8),
                                        borderType=cv2.BORDER_CONSTANT, borderValue=0)
                tooth[support == 0] = 0
                if context == "image":
                    global_tooth = cv2.resize(tooth, (width, height), interpolation=cv2.INTER_LINEAR)
            native = (cv2.resize(tooth, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
                      if context == "face" else global_tooth[area].copy())
            native[~mouth] = 0
            np.maximum(probability[area], native, out=probability[area])
            record.update({"status": "parsed", "max_tooth_probability": float(native.max()),
                           "candidate_pixels": int((native > 0).sum())})
            records.append(record)
        probability[protection > 0] = 0
        return TeethPrediction(probability, protection, {
            "detected_faces": len(detected), "accepted_geometry": len(regions), "regions": records,
            "search_windows": self.faces.search_windows, "search_limited": self.faces.search_limited,
            "at_capacity": len(detected) >= 8, "erosion_canonical_pixels": erosion,
            "context": context,
            "providers": self.parser.session.get_providers(), "fallback": self.parser.fallback,
            "model_sha256": self.parser.card["sha256"]})

    def close(self):
        if self.owns_parser:
            self.parser.close()
        if self.owns_faces:
            self.faces.close()
