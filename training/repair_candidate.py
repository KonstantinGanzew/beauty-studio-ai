"""Local ONNX research runner for known missing-pixel masks, with fresh CPU fallback."""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from beautystudio.model_store import digest


class RepairCandidate:
    def __init__(self, directory, device="cpu", profile_prefix=None):
        if device not in ("cpu", "dml"):
            raise ValueError("Select cpu or dml.")
        directory = Path(directory)
        self.card = json.loads((directory / "model.json").read_text(encoding="utf-8"))
        self.path = directory / "model.onnx"
        if digest(self.path) != self.card["onnx_sha256"] or self.card["architecture"] != "native-masked-repair-unet24-v1":
            raise ValueError("Research model differs from its export card.")
        self.device, self.fallback = device, None
        self.profile_prefix, self.profile_paths = profile_prefix, []
        self.session = None
        try:
            self._load(device)
        except Exception as error:
            if device == "cpu":
                raise
            self._to_cpu(error)

    def _load(self, device):
        if device == "dml" and "DmlExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("DirectML is unavailable.")
        options = ort.SessionOptions()
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.enable_mem_pattern = False
        options.intra_op_num_threads = 2
        if self.profile_prefix:
            options.enable_profiling = True
            options.profile_file_prefix = str(self.profile_prefix) + "-" + device
        providers = ["CPUExecutionProvider"] if device == "cpu" else ["DmlExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(self.path), sess_options=options, providers=providers)
        contract = {item.name: (item.type, item.shape[1]) for item in self.session.get_inputs()}
        if contract != {"image": ("tensor(float)", 3), "holes": ("tensor(float)", 1)}:
            raise ValueError("Unexpected restoration input contract.")
        output = self.session.get_outputs()
        if len(output) != 1 or output[0].name != "restored" or output[0].type != "tensor(float)" or output[0].shape[1] != 3:
            raise ValueError("Unexpected restoration output contract.")
        self.device = device

    def _close_session(self):
        if self.session is not None:
            if self.profile_prefix:
                path = self.session.end_profiling()
                if path:
                    self.profile_paths.append(path)
            self.session = None

    def _to_cpu(self, error):
        self._close_session()
        self.fallback = type(error).__name__
        self._load("cpu")

    def _run(self, feeds):
        return self.session.run(["restored"], feeds)[0]

    def predict(self, rgb, holes):
        if (rgb.dtype != np.float32 or rgb.ndim != 3 or rgb.shape[2] != 3
                or holes.dtype != np.float32 or holes.shape != rgb.shape[:2]
                or any(size < 64 or size > 512 or size % 4 for size in rgb.shape[:2])
                or not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1
                or not np.isin(holes, (0., 1.)).all()):
            raise ValueError("Expected native float32 RGB [0,1] and binary holes, sides 64..512 divisible by 4.")
        feeds = {"image": np.ascontiguousarray(rgb.transpose(2, 0, 1)[None]), "holes": np.ascontiguousarray(holes[None, None])}
        try:
            raw = self._run(feeds)
        except Exception as error:
            if self.device != "dml":
                raise
            self._to_cpu(error)
            raw = self.session.run(["restored"], feeds)[0]
        expected = (1, 3, *rgb.shape[:2])
        if raw.shape != expected or not np.isfinite(raw).all():
            raise ValueError("Invalid learned restoration output.")
        return raw[0].transpose(1, 2, 0).copy()

    def close(self):
        self._close_session()
