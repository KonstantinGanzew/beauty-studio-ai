"""Original runtime adapter for pinned RGB repair plus three learned mask outputs."""
import json

import numpy as np
import onnxruntime as ort

from beautystudio.model_store import ROOT, digest
from .pixelmaster_candidate import PixelMasterCandidate

ASSETS_SHA = "5242d571837a349e42e0c1b22f2708405399fe053b6ec90252df88670d4d1ea8"


class MultiheadCandidate(PixelMasterCandidate):
    def __init__(self, device="auto", profile_prefix=None):
        if device not in ("auto", "cpu", "dml"):
            raise ValueError("Unknown device.")
        catalog = ROOT / "data/examples/pixelmaster-multihead-assets-v1.json"
        if digest(catalog) != ASSETS_SHA:
            raise ValueError("Six-output model catalog changed.")
        metadata = json.loads(catalog.read_text(encoding="utf-8"))
        folder = ROOT / ".artifacts/pixelmaster-multihead-v1"
        for row in metadata["assets"]:
            path = folder / row["path"]
            if path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]:
                raise ValueError("Six-output ONNX or metadata changed.")
        self.path = folder / "blemish_multihead.onnx"
        self.weight_sha256 = digest(self.path)
        self.name, self.channels = "blemish_multihead", 4
        self.session = None
        self.fallback = None
        self.profile_prefix = str(profile_prefix) if profile_prefix else None
        self.profile_paths = []
        self.device = "dml" if device != "cpu" and "DmlExecutionProvider" in ort.get_available_providers() else "cpu"
        if device == "dml" and self.device == "cpu":
            self.fallback = "DirectML unavailable; loaded CPU."
        try:
            self._load(self.device)
        except Exception as error:
            if self.device != "dml":
                raise
            self.fallback = "DirectML initialization failed: " + type(error).__name__
            self._to_cpu()

    def _load(self, device):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if self.profile_prefix:
            options.enable_profiling = True
            options.profile_file_prefix = self.profile_prefix + "-" + device
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"] if device == "dml" else ["CPUExecutionProvider"]
        session = ort.InferenceSession(str(self.path), sess_options=options, providers=providers)
        session.disable_fallback()
        if len(session.get_inputs()) != 1 or len(session.get_outputs()) != 1:
            raise ValueError("Expected one RGB+mask input and one six-channel output.")
        inp, out = session.get_inputs()[0], session.get_outputs()[0]
        if (inp.type != "tensor(float)" or out.type != "tensor(float)"
                or len(inp.shape) != 4 or len(out.shape) != 4
                or inp.shape[0] not in (1, "batch") or out.shape[0] not in (1, "batch")
                or inp.shape[1:] != [4, 512, 512] or out.shape[1:] != [6, 512, 512]):
            raise ValueError("Unexpected six-output tensor contract.")
        self.input_name, self.output_name = inp.name, out.name
        self.session, self.device = session, device

    def predict_all(self, rgb, mask):
        if (rgb.dtype != np.float32 or rgb.shape != (512, 512, 3) or not np.isfinite(rgb).all()
                or rgb.min() < 0 or rgb.max() > 1 or mask.dtype != np.float32
                or mask.shape != rgb.shape[:2] or not np.isfinite(mask).all() or mask.min() < 0 or mask.max() > 1):
            raise ValueError("This pinned export requires aligned float32 RGB+mask 0..1 at exactly 512x512.")
        if self.session is None:
            raise RuntimeError("Candidate is closed.")
        inputs = np.ascontiguousarray(np.concatenate((rgb, mask[..., None]), axis=2).transpose(2, 0, 1)[None])
        try:
            result = self._run(inputs)
        except Exception as error:
            if self.device != "dml":
                raise
            self.fallback = "DirectML execution failed: " + type(error).__name__
            self._to_cpu()
            result = self._run(inputs)
        if result.shape != (1, 6, *rgb.shape[:2]) or result.dtype != np.float32 or not np.isfinite(result).all():
            raise ValueError("Invalid repair/mask outputs.")
        if result[:, 3:].min() < -1e-6 or result[:, 3:].max() > 1 + 1e-6:
            raise ValueError("Expected probability-like masks within 0..1.")
        return result[0].transpose(1, 2, 0).copy()

    def predict(self, rgb, mask=None):
        if mask is None:
            raise ValueError("A source skin mask is required.")
        return self.predict_all(rgb, mask)[..., :3]
