"""Check exported field-model CPU/DirectML equivalence and simulated GPU-failure recovery."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort

from training.field_inference import FieldCandidate


def verify(directory, output):
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new empty verification directory.")
    output.mkdir(parents=True, exist_ok=True)
    cpu, automatic = FieldCandidate(directory, "cpu"), FieldCandidate(directory, "auto")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_profiling = True
    options.profile_file_prefix = str(output / "execution")
    session = ort.InferenceSession(str(cpu.path), sess_options=options, providers=automatic.session.get_providers())
    differences = []
    for seed in (14, 2026):
        image = np.random.default_rng(seed).random((1, 4, cpu.tile, cpu.tile), dtype=np.float32)
        image[:, 3] = image[:, 3] >= .5
        expected, actual = cpu.predict(image), automatic.predict(image)
        profiled = session.run(["fields"], {"image": image})[0]
        error = float(np.abs(expected - actual).max())
        if not np.isfinite(actual).all() or error > 1e-4 or np.abs(actual - profiled).max() > 1e-4:
            raise ValueError("CPU/DirectML field output equivalence failed.")
        differences.append({"seed": seed, "maximum_absolute_difference": error})
    profile = Path(session.end_profiling())
    events = json.loads(profile.read_text(encoding="utf-8"))
    counts = Counter(event.get("args", {}).get("provider") for event in events
                     if event.get("cat") == "Node" and event.get("args", {}).get("provider"))
    fallback = "not applicable: DirectML unavailable or initialization failed"
    if "DmlExecutionProvider" in automatic.session.get_providers():
        class FailedSession:
            def get_providers(self):
                return ["DmlExecutionProvider", "CPUExecutionProvider"]

            def run(self, *args, **kwargs):
                raise RuntimeError("simulated GPU execution failure")

        automatic.session = FailedSession()
        recovered = automatic.predict(image)
        if not np.array_equal(recovered, expected) or automatic.session.get_providers() != ["CPUExecutionProvider"]:
            raise ValueError("CPU fallback did not recover identical fields.")
        fallback = "passed: simulated GPU execution failure recovered exact CPU output"
    result = {"model_sha256": cpu.card["sha256"], "module": cpu.module, "equivalence": differences,
              "profile_node_events_by_provider": dict(counts), "fallback_check": fallback,
              "input": "Two seeded synthetic float32 RGB+mask tiles; no quality or throughput claim.",
              "production_enabled": False}
    (output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(args.model_dir, args.output)
