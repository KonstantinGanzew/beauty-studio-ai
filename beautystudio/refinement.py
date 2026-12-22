"""Optional neural boundary refinement; SAM2 does not classify skin itself."""
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PIL import Image

from .imaging import as_rgb8
from .model_store import MODEL_DIR, model_path

EMBEDDINGS = ("image_embeddings.0", "image_embeddings.1", "image_embeddings.2")
MEAN = np.array([.485, .456, .406], np.float32)
STD = np.array([.229, .224, .225], np.float32)


def spread_points(binary: np.ndarray, count: int) -> np.ndarray:
    """Deterministic, separated interior prompts; an empty region stays empty."""
    if not binary.any():
        return np.empty((0, 2), np.float32)
    distance = cv2.distanceTransform(binary.astype(np.uint8), cv2.DIST_L2, 3)
    yy, xx = np.where(distance >= max(.5, float(distance.max()) * .2))
    points = np.stack([xx, yy], axis=-1).astype(np.float32) + .5
    selected = [int(np.argmax(distance[yy, xx]))]
    nearest = np.full(len(points), np.inf)
    for _ in range(count - 1):
        nearest = np.minimum(nearest, np.sum((points - points[selected[-1]]) ** 2, axis=-1))
        best = int(nearest.argmax())
        if nearest[best] < 4:
            break
        selected.append(best)
    return points[selected]


def choose_candidate(logits: np.ndarray, scores: np.ndarray, probability: np.ndarray,
                     component: np.ndarray) -> tuple[int | None, list[dict]]:
    """Agreement gates are engineering checks, not measured segmentation accuracy."""
    core = component & (probability >= .85)
    if not core.any():
        return None, []
    candidates = []
    for index in range(3):
        mask = cv2.resize(logits[index], probability.shape[::-1], interpolation=cv2.INTER_LINEAR) > 0
        coverage = float(np.mean(mask[core]))
        background = float(np.mean(probability[mask] < .1)) if mask.any() else 1.
        predicted_iou = float(scores[index])
        eligible = predicted_iou >= .7 and coverage >= .8 and background <= .05
        candidates.append({"index": index, "predicted_iou": predicted_iou, "core_coverage": coverage,
                           "background_fraction": background, "eligible": eligible})
    eligible = [item for item in candidates if item["eligible"]]
    if not eligible:
        return None, candidates
    best = max(eligible, key=lambda item: item["core_coverage"] - 3 * item["background_fraction"]
               + .1 * item["predicted_iou"])
    return best["index"], candidates


class SkinRefiner:
    def __init__(self, directory: Path = MODEL_DIR, device: str = "auto"):
        self.directory, self.device = directory, device
        self.encoder = self.decoder = None
        self.provider = "not loaded"
        self.fallback = None

    def _sessions(self, cpu=False):
        import onnxruntime as ort

        # Verify BOTH graphs and their external tensor files before ORT loads any.
        paths = {name: model_path("skin_refiner_" + name, self.directory)
                 for name in ("encoder", "encoder_data", "decoder", "decoder_data")}
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.enable_mem_pattern = False
        options.log_severity_level = 3
        providers = ["CPUExecutionProvider"]
        if not cpu and self.device != "cpu" and "DmlExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "DmlExecutionProvider")
        try:
            encoder = ort.InferenceSession(str(paths["encoder"]), options, providers=providers)
            decoder = ort.InferenceSession(str(paths["decoder"]), options, providers=providers)
        except Exception as error:
            if providers == ["CPUExecutionProvider"]:
                raise
            self.fallback = f"SAM2 DirectML не запустился, используется CPU: {type(error).__name__}"
            return self._sessions(cpu=True)
        expected = {"input_points", "input_labels", "input_boxes", *EMBEDDINGS}
        if ([item.name for item in encoder.get_inputs()] != ["pixel_values"]
                or set(item.name for item in decoder.get_inputs()) != expected
                or set(item.name for item in encoder.get_outputs()) != set(EMBEDDINGS)
                or set(item.name for item in decoder.get_outputs()) != {"iou_scores", "pred_masks", "object_score_logits"}):
            raise ValueError("Неожиданный контракт SAM2.")
        self.encoder, self.decoder = encoder, decoder
        self.provider = "+".join(encoder.get_providers())

    def predict(self, rgb: np.ndarray, points: np.ndarray, labels: np.ndarray,
                box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.encoder is None:
            self._sessions()
        image = Image.fromarray(as_rgb8(rgb)).resize((1024, 1024), Image.Resampling.BILINEAR)
        pixels = (np.array(image, np.float32) / 255 - MEAN) / STD
        feeds = {"input_points": np.ascontiguousarray(points[None, None], dtype=np.float32),
                 "input_labels": np.ascontiguousarray(labels[None, None], dtype=np.int64),
                 "input_boxes": np.ascontiguousarray(box[None, None], dtype=np.float32)}
        try:
            embeddings = self.encoder.run(list(EMBEDDINGS), {"pixel_values": pixels.transpose(2, 0, 1)[None]})
            feeds.update(zip(EMBEDDINGS, embeddings))
            scores, logits, object_logits = self.decoder.run(["iou_scores", "pred_masks", "object_score_logits"], feeds)
        except Exception as error:
            if "DmlExecutionProvider" not in self.provider:
                raise
            self.fallback = f"Ошибка SAM2 GPU, повтор на CPU: {type(error).__name__}"
            self.close()
            self._sessions(cpu=True)
            return self.predict(rgb, points, labels, box)
        if (scores.shape != (1, 1, 3) or logits.shape != (1, 1, 3, 256, 256)
                or object_logits.shape != (1, 1, 1)
                or not all(np.isfinite(value).all() for value in (scores, logits, object_logits))):
            raise ValueError("SAM2 вернула некорректный результат.")
        return logits[0, 0], scores[0, 0]

    def refine(self, rgb: np.ndarray, mask: np.ndarray, probability: np.ndarray,
               checkpoint: Callable[[], None] = lambda: None,
               progress: Callable[[float, str], None] = lambda *args: None) -> tuple[np.ndarray, dict]:
        if (mask.shape != rgb.shape[:2] or probability.shape != mask.shape or mask.dtype != np.uint8
                or not np.isfinite(probability).all() or probability.min() < 0 or probability.max() > 1):
            raise ValueError("Некорректная геометрия или вероятность маски кожи.")
        started = time.monotonic()
        height, width = mask.shape
        scale = min(1., 1200 / max(height, width))
        work_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        base = cv2.resize((mask > 0).astype(np.uint8), work_size, interpolation=cv2.INTER_NEAREST)
        low_probability = cv2.resize(probability, work_size, interpolation=cv2.INTER_LINEAR)
        count, components, stats, _ = cv2.connectedComponentsWithStats(base, 8)
        report = {"enabled": True, "components": count - 1, "refined_regions": 0,
                  "skipped_regions": 0, "changed_pixels": 0, "regions": [],
                  "provider": self.provider, "fallback": None}
        result = mask.copy()
        if not base.any():
            report["seconds"] = round(time.monotonic() - started, 3)
            return result, report
        # Nearest component ownership keeps overlapping crops order-independent.
        _, ownership = cv2.distanceTransformWithLabels(1 - base, cv2.DIST_L2, 5,
                                                       labelType=cv2.DIST_LABEL_CCOMP)
        ordered = sorted(range(1, count), key=lambda k: stats[k, cv2.CC_STAT_AREA], reverse=True)
        report["skipped_regions"] = max(0, len(ordered) - 16)
        for index, component_id in enumerate(ordered[:16]):
            checkpoint()
            progress(index / min(len(ordered), 16), f"Уточнение границ кожи {index + 1}/{min(len(ordered), 16)}")
            x, y, w, h, area = (int(value) for value in stats[component_id])
            if area < 12:
                report["skipped_regions"] += 1
                continue
            padding = max(8, round(max(w, h) * .15))
            sx0, sy0 = max(0, x-padding), max(0, y-padding)
            sx1, sy1 = min(work_size[0], x+w+padding), min(work_size[1], y+h+padding)
            local = components[sy0:sy1, sx0:sx1] == component_id
            local_probability = low_probability[sy0:sy1, sx0:sx1]
            positive = spread_points(local & (local_probability >= .85), 4)
            negative = spread_points((local_probability < .1)
                                     | ((components[sy0:sy1, sx0:sx1] > 0) & ~local), 6)
            if not len(positive):
                report["skipped_regions"] += 1
                continue
            point_scale = np.array([1024 / (sx1-sx0), 1024 / (sy1-sy0)], np.float32)
            points = np.concatenate([positive, negative]) * point_scale
            point_labels = np.array([1] * len(positive) + [0] * len(negative), np.int64)
            box = np.array([x-sx0, y-sy0, x+w-sx0, y+h-sy0], np.float32) * np.tile(point_scale, 2)
            x0, y0 = int(sx0 / work_size[0] * width), int(sy0 / work_size[1] * height)
            x1, y1 = int(np.ceil(sx1 / work_size[0] * width)), int(np.ceil(sy1 / work_size[1] * height))
            logits, scores = self.predict(rgb[y0:y1, x0:x1], points, point_labels, box)
            checkpoint()
            selected, candidates = choose_candidate(logits, scores, local_probability, local)
            region = {"bounds_xyxy": [x0, y0, x1, y1], "selected": selected, "candidates": candidates}
            report["regions"].append(region)
            if selected is None:
                report["skipped_regions"] += 1
                continue
            band = max(2, min(12, round(min(w, h) * .04)))
            inside = cv2.distanceTransform(local.astype(np.uint8), cv2.DIST_L2, 3)
            outside = cv2.distanceTransform((~local).astype(np.uint8), cv2.DIST_L2, 3)
            seed_y, seed_x = np.argwhere(local)[0]
            owner_id = ownership[sy0 + seed_y, sx0 + seed_x]
            boundary = (inside <= band) & (outside <= band) & (ownership[sy0:sy1, sx0:sx1] == owner_id)
            native_x = np.arange(x0, x1) * work_size[0] // width - sx0
            native_y = np.arange(y0, y1) * work_size[1] // height - sy0
            valid_x = (native_x >= 0) & (native_x < sx1-sx0)
            valid_y = (native_y >= 0) & (native_y < sy1-sy0)
            native_boundary = boundary[np.ix_(np.clip(native_y, 0, sy1-sy0-1), np.clip(native_x, 0, sx1-sx0-1))]
            native_boundary &= valid_y[:, None] & valid_x[None, :]
            native_logits = cv2.resize(logits[selected], (x1-x0, y1-y0), interpolation=cv2.INTER_LINEAR)
            proposed = np.where(native_logits > 0, np.rint(255 / (1 + np.exp(-np.clip(native_logits, -16, 16)))), 0).astype(np.uint8)
            previous = mask[y0:y1, x0:x1]
            # Keep source confidence for retained pixels. Only the boundary moves;
            # original interiors are not perforated by SAM2 texture responses.
            proposed = np.minimum(proposed, np.where(previous > 0, previous, 255).astype(np.uint8))
            result[y0:y1, x0:x1][native_boundary] = proposed[native_boundary]
            region["band_work_pixels"] = band
            report["refined_regions"] += 1
        for y in range(0, height, 256):
            report["changed_pixels"] += int(np.count_nonzero(result[y:y+256] != mask[y:y+256]))
        report.update(provider=self.provider, fallback=self.fallback, seconds=round(time.monotonic() - started, 3))
        return result, report

    def close(self):
        self.encoder = self.decoder = None
