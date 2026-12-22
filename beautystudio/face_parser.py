"""Local EasyPortrait semantic logits. Tooth labels are distinct from lips/skin."""
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .imaging import as_rgb8
from .model_store import digest

PARSER_CLASSES = ("background", "skin", "left brow", "right brow", "left eye", "right eye", "lips", "teeth")
PARSER_MEAN = np.array([143.55267075, 132.96705975, 126.94924335], np.float32)
PARSER_STD = np.array([60.2625333, 60.32740275, 59.30988645], np.float32)
PARSER_CHECKPOINT = "3543661ad51e08fe49c2f202fafc39d99d1a1c78e9de033c67b532ee5401ef40"


class FaceParser:
    def __init__(self, directory: Path, device="auto"):
        if device not in ("auto", "cpu"):
            raise ValueError("Device must be auto or cpu.")
        self.card = json.loads((directory / "model-card.json").read_text(encoding="utf-8"))
        card = self.card
        if (card.get("format_version") != 1 or card.get("architecture") != "easyportrait-resnet50-v1c-fpn"
                or card.get("checkpoint_sha256") != PARSER_CHECKPOINT
                or tuple(card.get("classes", ())) != PARSER_CLASSES
                or card.get("input_shape") != [1, 3, 1024, 1024]
                or card.get("output_shape") != [1, 8, 256, 256]
                or not np.array_equal(np.array(card.get("mean_rgb"), dtype=np.float32), PARSER_MEAN)
                or not np.array_equal(np.array(card.get("std_rgb"), dtype=np.float32), PARSER_STD)):
            raise ValueError("Unsupported face parser model card.")
        name = card.get("filename")
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".onnx"):
            raise ValueError("Invalid face parser filename.")
        self.path = directory / name
        if self.path.stat().st_size != card["bytes"] or digest(self.path) != card["sha256"]:
            raise ValueError("Face parser checksum mismatch.")
        self.fallback = None
        self.session = self.create_session(device == "auto")
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (len(inputs) != 1 or inputs[0].name != "image" or inputs[0].shape != [1, 3, 1024, 1024]
                or inputs[0].type != "tensor(float)" or len(outputs) != 1 or outputs[0].name != "logits"
                or outputs[0].shape != [1, 8, 256, 256] or outputs[0].type != "tensor(float)"):
            raise ValueError("Face parser ONNX contract mismatch.")

    def create_session(self, gpu):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        providers = ["CPUExecutionProvider"]
        if gpu and "DmlExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "DmlExecutionProvider")
        try:
            return ort.InferenceSession(str(self.path), options, providers=providers)
        except Exception as error:
            if len(providers) == 1:
                raise
            self.fallback = f"Face parser DirectML initialization failed: {type(error).__name__}; using CPU."
            return self.create_session(False)

    def logits(self, source):
        image = cv2.resize(as_rgb8(source), (1024, 1024), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        inputs = np.ascontiguousarray(((image - PARSER_MEAN) / PARSER_STD).transpose(2, 0, 1)[None])
        try:
            logits = self.session.run(["logits"], {"image": inputs})[0]
        except Exception as error:
            if "DmlExecutionProvider" not in self.session.get_providers():
                raise
            self.fallback = f"Face parser DirectML inference failed: {type(error).__name__}; using CPU."
            self.session = self.create_session(False)
            logits = self.session.run(["logits"], {"image": inputs})[0]
        if logits.shape != (1, 8, 256, 256) or not np.isfinite(logits).all():
            raise ValueError("Invalid face parser logits.")
        return logits[0].transpose(1, 2, 0)

    def probabilities(self, source, output_size=(1024, 1024)):
        if len(output_size) != 2 or any(type(n) is not int or not 1 <= n <= 2048 for n in output_size):
            raise ValueError("Parser probability output must be bounded by 2048 per side.")
        logits = cv2.resize(self.logits(source), output_size, interpolation=cv2.INTER_LINEAR)
        logits -= logits.max(axis=-1, keepdims=True)
        np.exp(logits, out=logits)
        logits /= logits.sum(axis=-1, keepdims=True)
        return logits

    def close(self):
        self.session = None
