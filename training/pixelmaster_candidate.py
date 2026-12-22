"""Independent ONNX research adapter. No PixelMaster source code or weights are bundled."""
import gc
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from beautystudio.model_store import ROOT, digest

CATALOG_SHA256 = "69b791352a03e6cbf75de72c6d5fd36a85e5c66540024d3f03508f4c323b525f"
CHANNELS = {"neutral_gray": 3, "face_skin_unify": 3, "qyg": 4, "blemish": 4}


def compose(source, endpoint, editable, strength=1.):
    """Apply endpoint once; do not multiply a network's mask into its residual twice."""
    if (source.dtype not in (np.uint8, np.uint16) or source.ndim != 3 or source.shape[2] != 3
            or endpoint.shape != source.shape or not np.isfinite(endpoint).all()
            or editable.shape != source.shape[:2] or editable.dtype != np.bool_
            or not np.isfinite(strength) or not 0 <= strength <= 1):
        raise ValueError("Invalid image, endpoint, hard protection or strength.")
    maximum = np.iinfo(source.dtype).max
    result = source.copy()
    values = source[editable].astype(np.float64)
    values += (np.clip(endpoint[editable], 0, 1).astype(np.float64) * maximum - values) * strength
    result[editable] = np.rint(np.clip(values, 0, maximum)).astype(source.dtype)
    return result


class PixelMasterCandidate:
    def __init__(self, name, device="auto", folder=None, profile_prefix=None):
        if name not in CHANNELS or device not in ("auto", "cpu", "dml"):
            raise ValueError("Unknown model or device.")
        catalog_path = ROOT / "data/examples/pixelmaster-assets-v1.json"
        if digest(catalog_path) != CATALOG_SHA256:
            raise ValueError("Pinned model catalog changed.")
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        folder = Path(folder) if folder else ROOT / ".artifacts/pixelmaster-audit-v1/model"
        prefix = f"ml/exports/retouch/{name}.onnx"
        for asset_path in (prefix, prefix + ".export.json"):
            row = next(row for row in catalog["assets"] if row["path"] == asset_path)
            path = folder / asset_path
            if path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]:
                raise ValueError("Pinned ONNX or export metadata changed.")
        self.path = folder / prefix
        self.weight_sha256 = digest(self.path)
        exported = json.loads((folder / (prefix + ".export.json")).read_text(encoding="utf-8"))
        if exported["onnx_sha256"] != self.weight_sha256:
            raise ValueError("Export metadata does not identify this weight.")
        self.name, self.channels = name, CHANNELS[name]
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
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.enable_mem_pattern = False
        if self.profile_prefix:
            options.enable_profiling = True
            options.profile_file_prefix = self.profile_prefix + "-" + device
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"] if device == "dml" else ["CPUExecutionProvider"]
        session = ort.InferenceSession(str(self.path), sess_options=options, providers=providers)
        session.disable_fallback()
        if len(session.get_inputs()) != 1 or len(session.get_outputs()) != 1:
            raise ValueError("Expected one RGB(+mask) input and one RGB endpoint.")
        inp, out = session.get_inputs()[0], session.get_outputs()[0]
        if (inp.type != "tensor(float)" or out.type != "tensor(float)" or len(inp.shape) != 4
                or len(out.shape) != 4 or inp.shape[1] != self.channels or out.shape[1] != 3):
            raise ValueError("Unexpected ONNX tensor contract.")
        self.input_name, self.output_name = inp.name, out.name
        self.session, self.device = session, device

    def _to_cpu(self):
        self.close()
        self._load("cpu")

    def _run(self, inputs):
        return self.session.run([self.output_name], {self.input_name: inputs})[0]

    def predict(self, rgb, mask=None):
        if (rgb.dtype != np.float32 or rgb.ndim != 3 or rgb.shape[2] != 3
                or min(rgb.shape[:2]) < 64 or max(rgb.shape[:2]) > 1024
                or any(size % 32 for size in rgb.shape[:2])
                or not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1):
            raise ValueError("Expected float32 RGB 0..1, spatial multiples of 32 between 64 and 1024.")
        if self.channels == 4:
            if (mask is None or mask.shape != rgb.shape[:2] or mask.dtype != np.float32
                    or not np.isfinite(mask).all() or mask.min() < 0 or mask.max() > 1):
                raise ValueError("A finite float32 0..1 face skin mask is required.")
            rgb = np.concatenate((rgb, mask[..., None]), axis=2)
        elif mask is not None:
            raise ValueError("This model has three channels; protection is applied after inference.")
        if self.session is None:
            raise RuntimeError("Candidate is closed.")
        inputs = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
        try:
            result = self._run(inputs)
        except Exception as error:
            if self.device != "dml":
                raise
            self.fallback = "DirectML execution failed: " + type(error).__name__
            self._to_cpu()
            result = self._run(inputs)
        expected = (1, 3, rgb.shape[0], rgb.shape[1])
        if result.shape != expected or result.dtype != np.float32 or not np.isfinite(result).all():
            raise ValueError("Invalid ONNX RGB endpoint.")
        return result[0].transpose(1, 2, 0).copy()

    def close(self):
        if self.session is not None and self.profile_prefix:
            self.profile_paths.append(self.session.end_profiling())
        self.session = None
        gc.collect()
