"""Local neural facial landmarks and conservative masks for protected features.

Landmarks provide geometry, not pixel-accurate semantic segmentation. The filled
feature hulls deliberately cover the whole eye opening, mouth and eyebrow area;
they must not be used as sclera, tooth or hair masks for specialised retouching.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from .model_store import MODEL_DIR, model_path

MAX_FACES = 8
FEATURES = ("LEFT_EYE", "RIGHT_EYE", "LEFT_EYEBROW", "RIGHT_EYEBROW", "LIPS")


@dataclass
class FaceProtection:
    mask: np.ndarray
    detected: int
    accepted: int
    rejected: int
    at_capacity: bool
    regions: list[dict]
    search_windows: int = 1
    raw_candidates: int = 0
    search_limited: bool = False


def feature_indexes() -> dict[str, list[int]]:
    from mediapipe.tasks.python.vision.face_landmarker import FaceLandmarksConnections

    return {name.lower(): sorted({index for edge in getattr(
        FaceLandmarksConnections, "FACE_LANDMARKS_" + name) for index in (edge.start, edge.end)})
        for name in FEATURES}


def rasterize_features(shape: tuple[int, int], faces: list[np.ndarray], margin: float,
                       indexes: dict[str, list[int]] | None = None) -> FaceProtection:
    """Map normalised neural coordinates to the original image, without resampling it."""
    import cv2

    height, width = shape
    if height < 1 or width < 1 or not np.isfinite(margin) or not 0 <= margin <= .05:
        raise ValueError("Invalid face protection dimensions or margin.")
    if indexes is None:
        indexes = feature_indexes()
    mask = np.zeros(shape, np.uint8)
    accepted, rejected, regions = 0, 0, []
    for face in faces:
        if face.shape != (478, 2) or not np.isfinite(face).all():
            rejected += 1
            continue
        points = face * [width, height]
        low, high = points.min(axis=0), points.max(axis=0)
        face_width, face_height = high - low
        # Reject degenerate or wildly extrapolated geometry, retaining warnings.
        if (min(face_width, face_height) < 8 or face_width > width * 2 or face_height > height * 2
                or high[0] < 0 or high[1] < 0 or low[0] >= width or low[1] >= height
                or (np.abs(points) > max(width, height) * 4).any()):
            rejected += 1
            continue
        radius = int(np.ceil(face_width * margin))
        face_regions = []
        for name, landmark_indexes in indexes.items():
            polygon = cv2.convexHull(np.rint(points[landmark_indexes]).astype(np.int32))
            # LINE_8 leaves an explicit binary mask; inward feathering occurs later.
            cv2.fillConvexPoly(mask, polygon, 255, lineType=cv2.LINE_8)
            if radius:
                cv2.polylines(mask, [polygon], True, 255, radius * 2, lineType=cv2.LINE_8)
            face_regions.append(name)
        accepted += 1
        regions.append({"bounds_xyxy": [round(float(value), 2) for value in (*low, *high)],
                        "margin_pixels": radius, "features": face_regions})
    return FaceProtection(mask, len(faces), accepted, rejected, len(faces) >= MAX_FACES, regions)


class FaceEngine:
    def __init__(self, directory: Path = MODEL_DIR):
        self.directory = directory
        self.runner = None
        self.search_windows = 0
        self.raw_candidates = 0
        self.search_limited = False

    def landmarks(self, rgb: np.ndarray, checkpoint: Callable[[], None] = lambda: None,
                  include_depth: bool = False) -> list[np.ndarray]:
        import mediapipe as mp
        from .imaging import as_rgb8

        if self.runner is None:
            options = mp.tasks.vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(
                    model_asset_path=str(model_path("face_landmarks", self.directory)),
                    delegate=mp.tasks.BaseOptions.Delegate.CPU,
                ),
                running_mode=mp.tasks.vision.RunningMode.IMAGE,
                num_faces=MAX_FACES,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
            self.runner = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        height, width = rgb.shape[:2]
        faces = []
        self.search_windows = self.raw_candidates = 0
        # A global pass finds large faces; native crops make smaller faces large
        # enough for the short-range detector. Overlap reduces crop-boundary misses.
        windows = detection_windows(width, height)
        self.search_limited = len(windows) == 1 and (width != height or width > 1024 or min(width, height) < 64)
        for x, y, window_width, window_height in windows:
            checkpoint()
            image = Image.fromarray(as_rgb8(rgb[y:y + window_height, x:x + window_width]))
            image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
            result = self.runner.detect(mp.Image(
                image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image),
            ))
            self.search_windows += 1
            self.raw_candidates += len(result.face_landmarks)
            for landmarks in result.face_landmarks:
                coordinates = ([(point.x, point.y, point.z) for point in landmarks] if include_depth
                               else [(point.x, point.y) for point in landmarks])
                candidate = np.array(coordinates, dtype=np.float64)
                candidate[:, :2] = (candidate[:, :2] * [window_width, window_height] + [x, y]) / [width, height]
                if include_depth:
                    # MediaPipe relative depth is scaled like x, including in cropped windows.
                    candidate[:, 2] *= window_width / width
                if not any(same_face(candidate[:, :2], known[:, :2]) for known in faces):
                    faces.append(candidate)
                    if len(faces) == MAX_FACES:
                        return faces
        return faces

    def landmarks3d(self, rgb: np.ndarray, checkpoint: Callable[[], None] = lambda: None) -> list[np.ndarray]:
        return self.landmarks(rgb, checkpoint, include_depth=True)

    def protect(self, rgb: np.ndarray, margin: float = .015,
                checkpoint: Callable[[], None] = lambda: None) -> FaceProtection:
        result = rasterize_features(rgb.shape[:2], self.landmarks(rgb, checkpoint), margin)
        result.search_windows = self.search_windows
        result.raw_candidates = self.raw_candidates
        result.search_limited = self.search_limited
        return result

    def close(self):
        if self.runner is not None:
            self.runner.close()
            self.runner = None


def detection_windows(width: int, height: int) -> list[tuple[int, int, int, int]]:
    windows = [(0, 0, width, height)]
    tile = min(1024, width, height)
    if min(width, height) < 64 or width == height == tile:
        return windows
    # Cap work for extremely thin panoramas; such images are outside the portrait
    # target. Global analysis still runs, but a warning is recorded by the caller.
    count_x = int(np.ceil((width - tile) / (tile * .75))) + 1
    count_y = int(np.ceil((height - tile) / (tile * .75))) + 1
    if count_x * count_y + 1 > 128:
        return windows
    for y in np.linspace(0, height - tile, count_y, dtype=int).tolist():
        for x in np.linspace(0, width - tile, count_x, dtype=int).tolist():
            windows.append((x, y, tile, tile))
    return windows


def same_face(first: np.ndarray, second: np.ndarray) -> bool:
    """Geometric duplicate suppression within a single photo; no identity matching."""
    if first.shape != (478, 2) or second.shape != (478, 2):
        return False
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        return False
    low1, high1 = first.min(axis=0), first.max(axis=0)
    low2, high2 = second.min(axis=0), second.max(axis=0)
    overlap = np.maximum(0, np.minimum(high1, high2) - np.maximum(low1, low2)).prod()
    area1, area2 = (high1 - low1).prod(), (high2 - low2).prod()
    return bool(overlap / max(1e-12, area1 + area2 - overlap) > .4)
