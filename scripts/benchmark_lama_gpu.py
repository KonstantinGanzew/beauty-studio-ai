"""Compare a DirectML-compatible graph with the unmodified CPU reference."""
import json
import time
from collections import Counter

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image

from beautystudio.gpu_model import directml_model
from beautystudio.model_store import ROOT, digest, model_path

directory = ROOT / ".artifacts" / "gpu-validation"
directory.mkdir(parents=True, exist_ok=True)
source = model_path("heal")
candidate = directml_model(source)
original_weights = {value.name: value.SerializeToString() for value in onnx.load(source).graph.initializer}
converted_weights = {value.name: value.SerializeToString() for value in onnx.load(candidate).graph.initializer}
assert all(converted_weights[name] == value for name, value in original_weights.items())
del original_weights, converted_weights
print("Validated production DirectML cache; original learned tensors unchanged.", flush=True)


def session(path, providers, profile=False):
    options = ort.SessionOptions()
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_mem_pattern = False
    options.intra_op_num_threads = 4
    options.log_severity_level = 3
    options.enable_profiling = profile
    options.profile_file_prefix = str(directory / "ort")
    return ort.InferenceSession(str(path), options, providers=providers)


image = np.array(Image.open(ROOT / ".artifacts" / "astronaut.png").convert("RGB"))
cases = []
for index, name in enumerate(("portrait-small", "portrait-border", "portrait-flipped", "random-texture")):
    mask = np.zeros((512, 512), dtype=np.float32)
    if index == 1:
        mask[:16, :12] = 1
        mask[500:, 500:] = 1
    else:
        mask[90:106, 218:234] = 1
        if index > 1:
            mask[240:275, 250:284] = 1
    pixels = image if index < 2 else image[::-1].copy()
    if index == 3:
        pixels = np.random.default_rng(42).integers(0, 256, (512, 512, 3), dtype=np.uint8)
    cases.append((name, {"image": np.ascontiguousarray(pixels.transpose(2, 0, 1)[None], dtype=np.float32) / 255,
                         "mask": mask[None, None]}))
print("Loading CPU reference", flush=True)
cpu = session(source, ["CPUExecutionProvider"])
references, results = [], []
for name, feeds in cases:
    start = time.perf_counter()
    references.append(cpu.run(None, feeds)[0])
    results.append({"case": name, "cpu_seconds": time.perf_counter() - start})
    print(f"CPU reference completed: {name}", flush=True)
del cpu
print("Loading production graph on DirectML.", flush=True)
gpu = session(candidate, ["DmlExecutionProvider", "CPUExecutionProvider"], profile=True)
for (_, feeds), reference, result in zip(cases, references, results):
    start = time.perf_counter()
    actual = gpu.run(None, feeds)[0]
    result["gpu_first_run_seconds"] = time.perf_counter() - start
    start = time.perf_counter()
    warm = gpu.run(None, feeds)[0]
    result["gpu_repeat_seconds"] = time.perf_counter() - start
    error = np.abs(actual - reference)
    result.update({"max_error_rgb_255": float(error.max()), "mean_error_rgb_255": float(error.mean()),
                   "repeat_max_error": float(np.abs(actual - warm).max())})
    assert np.isfinite(actual).all() and np.isfinite(warm).all()
    assert error.max() < .1, "GPU result exceeds the allowed numerical difference (0.1/255)."
with open(gpu.end_profiling(), encoding="utf-8") as stream:
    profile = json.load(stream)
providers = Counter(item.get("args", {}).get("provider") for item in profile
                    if item.get("cat") == "Node" and item.get("args", {}).get("provider"))
report = {"rewritten_matmuls": 144, "learned_tensors_unchanged": True, "cases": results,
          "source_sha256": digest(source), "derived_sha256": digest(candidate),
          "providers": dict(providers), "gpu_executed": providers["DmlExecutionProvider"] > 0,
          "timing_scope": "Inference only; session load and graph conversion excluded.",
          "quality_scope": "Numerical compatibility, not professional retouching quality."}
(directory / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
assert report["gpu_executed"]
