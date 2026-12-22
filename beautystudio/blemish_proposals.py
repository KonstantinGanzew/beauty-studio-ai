"""Local neural region suggestions. They are never automatic Heal authorization."""
import json

import numpy as np
import onnxruntime as ort

from .imaging import as_rgb8
from .model_store import digest

ARCHITECTURE = "modelscope-detection-unet-proposal-v1"
FILES = {"joint_20210926.pth": (227618450, "c9e1388b19d9334c90db08308c86de208f535920ee381ae8a9cb63484a78351a")}
MODEL_FILENAME = "blemish-proposals.onnx"
MODEL_BYTES = 72138161
MODEL_SHA256 = "2641b4ba35ef98f7acb3c3f6ffc928c2781878427b21a75c3ac039ed1e165649"


class BlemishCandidate:
    def __init__(self, directory, device="auto"):
        self.card = json.loads((directory / "model-card.json").read_text(encoding="utf-8"))
        card = self.card
        if (card.get("format_version") != 1 or card.get("architecture") != ARCHITECTURE
                or card.get("production_enabled") is not False or card.get("ground_truth") is not False
                or card.get("intended_use") != "annotation-proposal-only" or device not in ("auto", "cpu")
                or card.get("filename") != "blemish-proposals.onnx"
                or card.get("source_checkpoint_sha256") != FILES["joint_20210926.pth"][1]):
            raise ValueError("Unsupported annotation proposal model card.")
        self.path = directory / card["filename"]
        if digest(self.path) != card.get("sha256") or self.path.stat().st_size != card.get("bytes"):
            raise ValueError("Proposal model checksum mismatch.")
        self.fallback = None
        providers = ["CPUExecutionProvider"]
        if device == "auto" and "DmlExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "DmlExecutionProvider")
        try:
            self.session = self.create_session(providers)
        except Exception as error:
            if providers == ["CPUExecutionProvider"]:
                raise
            self.fallback = "DirectML -> CPU: " + type(error).__name__
            self.session = self.create_session(["CPUExecutionProvider"])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (len(inputs) != 1 or inputs[0].name != "image" or inputs[0].type != "tensor(float)"
                or inputs[0].shape != [1, 3, "height", "width"] or len(outputs) != 1
                or outputs[0].name != "probability" or outputs[0].type != "tensor(float)"
                or outputs[0].shape != [1, 1, "height", "width"]):
            raise ValueError("Unexpected proposal ONNX graph contract.")

    def create_session(self, providers):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        return ort.InferenceSession(str(self.path), sess_options=options, providers=providers)

    def predict(self, rgb):
        if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3
                or min(rgb.shape[:2]) < 1 or rgb.shape[0] * rgb.shape[1] > 24_000_000):
            raise ValueError("Expected RGB8 <=24 MP.")
        image = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)
        try:
            output = self.session.run(None, {"image": image})[0]
        except Exception as error:
            if "DmlExecutionProvider" not in self.session.get_providers():
                raise
            self.fallback = "DirectML -> CPU: " + type(error).__name__
            self.session = self.create_session(["CPUExecutionProvider"])
            output = self.session.run(None, {"image": image})[0]
        probability = output[0, 0]
        if (probability.shape != rgb.shape[:2] or not np.isfinite(probability).all()
                or probability.min() < 0 or probability.max() > 1):
            raise ValueError("Invalid proposal prediction.")
        return probability


def positions(length, tile=768, stride=576):
    last = max(0, length - tile)
    return sorted(set([*range(0, last + 1, stride), last]))


class BlemishProposalEngine:
    """Native-scale, overlapping proposals confined to a predicted skin support."""
    def __init__(self, model):
        self.model = model

    def predict(self, rgb, skin, checkpoint=lambda: None, progress=lambda fraction, text: None):
        if (rgb.dtype not in (np.uint8, np.uint16) or rgb.ndim != 3 or rgb.shape[-1] != 3
                or skin.dtype != np.uint8 or skin.shape != rgb.shape[:2] or min(skin.shape) < 1
                or skin.size > 60_000_000):
            raise ValueError("Expected aligned RGB8/RGB16 and an 8-bit skin mask, at most 60 MP.")
        height, width = skin.shape
        ys, xs = positions(height), positions(width)
        if len(ys) * len(xs) > 512:
            raise ValueError("Слишком много участков для поиска предложений. Разделите снимок на области.")
        windows = [(y, x) for y in ys for x in xs if skin[y:y+768, x:x+768].any()]
        scores = np.zeros((height, width), np.float32)
        total = np.zeros_like(scores)
        ramp = np.maximum(.05, np.hanning(768)).astype(np.float32)
        weight = ramp[:, None] * ramp[None, :]
        for index, (y, x) in enumerate(windows):
            checkpoint()
            tile = as_rgb8(rgb[y:y+768, x:x+768])
            h, w = tile.shape[:2]
            padded = np.pad(tile, ((0, 768-h), (0, 768-w), (0, 0)), mode="edge")
            prediction = self.model.predict(padded)[:h, :w]
            scores[y:y+h, x:x+w] += prediction * weight[:h, :w]
            total[y:y+h, x:x+w] += weight[:h, :w]
            progress((index + 1) / max(1, len(windows)), f"Поиск участков: {index + 1}/{len(windows)}")
        for y in range(0, height, 256):
            checkpoint()
            area = np.s_[y:y+256]
            np.divide(scores[area], total[area], out=scores[area], where=total[area] > 0)
            scores[area][skin[area] == 0] = 0
        return scores, {"model_sha256": self.model.card["sha256"], "tile_size": 768, "stride": 576,
                        "tiles": len(windows), "providers": self.model.session.get_providers(),
                        "fallback": self.model.fallback, "review_required": True, "ground_truth": False,
                        "protocol": "native-skin-gated-proposals-v1",
                        "limitations": ["May mark moles, freckles, makeup or hair; may miss actual blemishes.",
                                        "Native tiling differs from upstream face crops and whole-image annotation hints.",
                                        "Not calibrated defect probabilities; no automatic removal authorization."]}

    def close(self):
        self.model.session = None

