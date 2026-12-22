"""Local donor score inference with explicit DirectML-to-fresh-CPU recovery."""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from beautystudio.model_store import digest


class TransportCandidate:
    def __init__(self, directory, device="cpu", profile_prefix=None):
        if device not in ("cpu", "dml"):
            raise ValueError("Select cpu or dml.")
        directory = Path(directory)
        self.card = json.loads((directory / "model.json").read_text(encoding="utf-8"))
        self.path = directory / "model.onnx"
        if self.card["architecture"] != "native-skin-donor-ranker-48-v1" or digest(self.path) != self.card["onnx_sha256"]:
            raise ValueError("Invalid donor-ranker export card.")
        self.session = None
        self.device, self.fallback = device, None
        self.profile_prefix, self.profile_paths = profile_prefix, []
        try:
            self._load(device)
        except Exception as error:
            if device == "cpu":
                raise
            self._cpu(error)

    def _load(self, device):
        if device == "dml" and "DmlExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("DirectML unavailable.")
        options = ort.SessionOptions()
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.enable_mem_pattern = False
        options.intra_op_num_threads = 2
        if self.profile_prefix:
            options.enable_profiling = True
            options.profile_file_prefix = str(self.profile_prefix) + "-" + device
        providers = ["CPUExecutionProvider"] if device == "cpu" else ["DmlExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(self.path), sess_options=options, providers=providers)
        incoming, outgoing = self.session.get_inputs(), self.session.get_outputs()
        if (len(incoming) != 1 or incoming[0].name != "candidates" or incoming[0].type != "tensor(float)"
                or incoming[0].shape[1:] != [9, 48, 48] or len(outgoing) != 1 or outgoing[0].name != "scores"
                or outgoing[0].type != "tensor(float)" or len(outgoing[0].shape) != 1):
            raise ValueError("Unexpected donor ranker contract.")
        self.device = device

    def _close(self):
        if self.session is not None:
            if self.profile_prefix:
                self.profile_paths.append(self.session.end_profiling())
            self.session = None

    def _cpu(self, error):
        self._close()
        self.fallback = type(error).__name__
        self._load("cpu")

    def _run(self, feeds):
        return self.session.run(["scores"], feeds)[0]

    def predict(self, candidates):
        if (candidates.dtype != np.uint8 or candidates.ndim != 4 or candidates.shape[1:] != (9, 48, 48)
                or not 1 <= len(candidates) <= 384 or not np.isin(candidates[:, 6:], (0, 255)).all()):
            raise ValueError("Expected 1..384 uint8 native donor inputs with binary support/visibility channels.")
        feeds = {"candidates": np.ascontiguousarray(candidates, dtype=np.float32) / 255}
        try:
            result = self._run(feeds)
        except Exception as error:
            if self.device != "dml":
                raise
            self._cpu(error)
            result = self.session.run(["scores"], feeds)[0]
        if result.shape != (len(candidates),) or not np.isfinite(result).all():
            raise ValueError("Invalid donor scores.")
        return result

    def close(self):
        self._close()
