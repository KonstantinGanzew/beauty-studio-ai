"""Profile a fixed-size research field network on CPU and actual DirectML kernels."""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort

from training.field_inference import FieldCandidate
from training.mattifier_fixtures import scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Benchmark output must be new or empty.")
    if "DmlExecutionProvider" not in ort.get_available_providers():
        raise ValueError("This comparison requires ONNX Runtime DirectML.")
    cpu = FieldCandidate(args.model_dir, "cpu")
    if cpu.module != "mattifier":
        raise ValueError("Expected a Mattifier candidate.")
    args.output.mkdir(parents=True, exist_ok=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_profiling = True
    options.profile_file_prefix = str(args.output / "directml-ort")
    gpu = ort.InferenceSession(str(cpu.path), options, providers=["DmlExecutionProvider", "CPUExecutionProvider"])
    results = []
    for seed in (32060, 32061, 32110):
        source, _, editable, _ = scene(seed, cpu.tile, seed != 32060)
        inputs = np.concatenate((source.astype(np.float32) / 255, editable[..., None]), axis=-1)
        inputs = np.ascontiguousarray(inputs.transpose(2, 0, 1)[None])
        for repetition in range(3):
            started = time.perf_counter()
            a = cpu.predict(inputs)
            cpu_seconds = time.perf_counter() - started
            started = time.perf_counter()
            b = gpu.run(["fields"], {"image": inputs})[0]
            gpu_seconds = time.perf_counter() - started
            error = float(np.abs(a - b).max())
            assert error < 1e-5 and np.isfinite(b).all()
            results.append({"seed": seed, "repetition": repetition, "warm": repetition > 0,
                            "cpu_seconds": cpu_seconds, "directml_seconds": gpu_seconds,
                            "max_absolute_linear_rgb_field_error": error})
    profile = Path(gpu.end_profiling())
    counts = dict(Counter(event.get("args", {}).get("provider")
                          for event in json.loads(profile.read_text()) if event.get("args", {}).get("provider")))
    assert counts.get("DmlExecutionProvider", 0) > 0
    report = {"model_sha256": cpu.card["sha256"], "tile_size": cpu.tile, "runs": results,
              "profile_kernel_counts": counts, "providers": gpu.get_providers(),
              "session_initialization_excluded": True, "directml_profiling_enabled": True,
              "limitations": "Small synthetic tile; not a full portrait benchmark or quality measurement."}
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
