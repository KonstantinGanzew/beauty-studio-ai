"""Actual pretrained neural inference. No filter-based fallback."""

import logging
from pathlib import Path
from threading import Event
from typing import Callable

import numpy as np
from PIL import Image

from .imaging import as_rgb8, pad_tile, sample_max
from .faces import FaceEngine
from .model_store import MODEL_DIR, model_path
from .refinement import SkinRefiner

log = logging.getLogger(__name__)


class Cancelled(Exception):
    pass


def checkpoint(cancel: Event) -> None:
    if cancel.is_set():
        raise Cancelled("Обработка отменена.")


class SkinEngine:
    def __init__(self, directory: Path = MODEL_DIR):
        self.directory = directory
        self.runner = None

    def predict(self, rgb: np.ndarray, region: str = "both") -> np.ndarray:
        import mediapipe as mp

        if self.runner is None:
            options = mp.tasks.vision.ImageSegmenterOptions(
                base_options=mp.tasks.BaseOptions(
                    model_asset_path=str(model_path("skin", self.directory)),
                    delegate=mp.tasks.BaseOptions.Delegate.CPU,
                ),
                running_mode=mp.tasks.vision.RunningMode.IMAGE,
                output_category_mask=False,
                output_confidence_masks=True,
            )
            self.runner = mp.tasks.vision.ImageSegmenter.create_from_options(options)
        # Avoid allocating six full-resolution confidence maps for a 60 MP file.
        image = Image.fromarray(as_rgb8(rgb))
        image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        result = self.runner.segment(mp.Image(
            image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image),
        ))
        indexes = {"face": [3], "body": [2], "both": [2, 3]}[region]
        confidence = sum(result.confidence_masks[i].numpy_view().squeeze(axis=-1)
                         if result.confidence_masks[i].numpy_view().ndim == 3
                         else result.confidence_masks[i].numpy_view() for i in indexes)
        low = Image.fromarray(np.clip(confidence, 0, 1).astype(np.float32))
        return np.array(low.resize((rgb.shape[1], rgb.shape[0]), Image.Resampling.BILINEAR))

    def close(self):
        if self.runner is not None:
            self.runner.close()
            self.runner = None


class HealEngine:
    def __init__(self, directory: Path = MODEL_DIR, device: str = "auto"):
        self.directory = directory
        self.device = device
        self.runner = None
        self.provider = "not loaded"
        self.fallback = None

    def _create_session(self, cpu: bool = False):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = 4
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.enable_mem_pattern = False  # Required by DirectML.
        providers = ["CPUExecutionProvider"]
        if not cpu and self.device != "cpu" and "DmlExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "DmlExecutionProvider")
        try:
            source = model_path("heal", self.directory)
            if "DmlExecutionProvider" in providers:
                from .gpu_model import directml_model
                source = directml_model(source)
            runner = ort.InferenceSession(
                str(source), sess_options=options, providers=providers,
            )
        except Exception as error:
            if providers == ["CPUExecutionProvider"]:
                raise
            self.fallback = f"DirectML не запустился; используется CPU: {type(error).__name__}"
            log.warning(self.fallback)
            return self._create_session(cpu=True)
        inputs = {item.name: item.shape for item in runner.get_inputs()}
        if (set(inputs) != {"image", "mask"} or inputs["image"][1:] != [3, 512, 512]
                or inputs["mask"][1:] != [1, 512, 512]
                or any(shape[0] not in (1, "batch") for shape in inputs.values())):
            raise ValueError(f"Неожиданный контракт LaMa: {inputs}")
        self.provider = "+".join(runner.get_providers())
        return runner

    def predict_tile(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        maximum = sample_max(image)
        if self.runner is None:
            self.runner = self._create_session()
        feeds = {
            "image": np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32) / maximum,
            "mask": np.ascontiguousarray((mask > 0)[None, None], dtype=np.float32),
        }
        try:
            prediction = self.runner.run(None, feeds)[0]
        except Exception as error:
            if "DmlExecutionProvider" not in self.runner.get_providers():
                raise
            self.fallback = f"Ошибка GPU; повтор на CPU: {type(error).__name__}"
            log.warning(self.fallback)
            self.runner = self._create_session(cpu=True)
            prediction = self.runner.run(None, feeds)[0]
        if prediction.shape != (1, 3, 512, 512) or not np.isfinite(prediction).all():
            raise ValueError("LaMa вернула некорректный результат.")
        # This pinned ONNX export already returns 0..255, not 0..1.
        return np.clip(np.rint(prediction[0].transpose(1, 2, 0) * (maximum / 255)),
                       0, maximum).astype(image.dtype)

    def predict(self, rgb: np.ndarray, mask: np.ndarray, cancel: Event,
                progress: Callable[[float, str], None]) -> np.ndarray:
        height, width = rgb.shape[:2]
        windows = []
        # Native pixels, overlapping 512px tiles, 64px context on each side.
        for y in range(-64, height, 384):
            for x in range(-64, width, 384):
                if mask[max(0, y):min(height, y + 512), max(0, x):min(width, x + 512)].any():
                    windows.append((x, y))
        if len(windows) > 64:
            raise ValueError("Выбрано более 64 участков. Обрабатывайте дефекты небольшими группами.")
        output = rgb.copy()
        total_weight = np.zeros((height, width), dtype=np.uint16)
        ramp = np.minimum(np.minimum(np.arange(512) + 1, 512 - np.arange(512)), 64)
        weight = np.minimum(ramp[:, None], ramp[None, :]).astype(np.uint16)
        for index, (x, y) in enumerate(windows):
            checkpoint(cancel)
            progress(index / len(windows), f"Восстановление участка {index + 1}/{len(windows)}")
            prediction = self.predict_tile(pad_tile(rgb, x, y), pad_tile(mask, x, y))
            checkpoint(cancel)
            x0, y0, x1, y1 = max(0, x), max(0, y), min(width, x + 512), min(height, y + 512)
            tile_slice = np.s_[y0 - y:y1 - y, x0 - x:x1 - x]
            area = np.s_[y0:y1, x0:x1]
            new_weight = weight[tile_slice] * (mask[area] > 0)
            old_weight = total_weight[area]
            summed = old_weight + new_weight
            numerator = (output[area].astype(np.float32) * old_weight[..., None]
                         + prediction[tile_slice].astype(np.float32) * new_weight[..., None])
            blended = np.clip(np.rint(numerator / np.maximum(summed[..., None], 1)),
                              0, sample_max(rgb)).astype(rgb.dtype)
            changed = new_weight > 0
            output[area][changed] = blended[changed]
            total_weight[area] = summed
        return output


class Engines:
    def __init__(self, directory: Path = MODEL_DIR, device: str = "auto"):
        self.directory, self.device = directory, device
        self._teeth = None
        self._face_parser = None
        self._face_skin = None
        self._proposals = None
        self.skin = SkinEngine(directory)
        self.faces = FaceEngine(directory)
        self.heal = HealEngine(directory, device)
        self.refiner = SkinRefiner(directory, device)

    @property
    def proposals(self):
        if self._proposals is None:
            from .blemish_proposals import BlemishCandidate, BlemishProposalEngine, MODEL_BYTES, MODEL_FILENAME, MODEL_SHA256
            from .model_store import digest
            directory = self.directory / "blemish_proposals"
            path = directory / MODEL_FILENAME
            if not path.is_file() or not (directory / "model-card.json").is_file():
                raise ValueError("Установите дополнительный пакет подсказок Heal по инструкции HEAL_PROPOSALS.md.")
            if path.stat().st_size != MODEL_BYTES or digest(path) != MODEL_SHA256:
                raise ValueError("Контрольная сумма модели подсказок Heal не совпадает.")
            self._proposals = BlemishProposalEngine(BlemishCandidate(directory, self.device))
        return self._proposals

    @property
    def face_parser(self):
        if self._face_parser is None:
            from .face_parser import FaceParser
            directory = self.directory / "face_parser"
            if not (directory / "model-card.json").is_file():
                raise ValueError("Установите дополнительный пакет модели лица по инструкции FACE_SKIN.md (тот же пакет, что для White Teeth).")
            self._face_parser = FaceParser(directory, self.device)
        return self._face_parser

    @property
    def teeth(self):
        if self._teeth is None:
            from .teeth import TeethEngine
            self._teeth = TeethEngine(self.face_parser, self.faces, owns_parser=False)
        return self._teeth

    @property
    def face_skin(self):
        if self._face_skin is None:
            from .skin_detail import FaceSkinEngine
            self._face_skin = FaceSkinEngine(self.face_parser, self.skin)
        return self._face_skin

    @property
    def volumes(self):
        from .volumes import PortraitVolumeEngine
        return PortraitVolumeEngine(self.faces, self.skin)

    def close(self):
        self.skin.close()
        self.faces.close()
        self.heal.runner = None
        self.refiner.close()
        if self._proposals is not None:
            self._proposals.close()
            self._proposals = None
        if self._teeth is not None:
            self._teeth.close()
            self._teeth = None
        self._face_skin = None
        if self._face_parser is not None:
            self._face_parser.close()
            self._face_parser = None
