"""Compare reviewed, hash-pinned upstream modules with the adapted raw-mask path and local runtimes."""

import argparse
from collections import Counter
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import onnxruntime as ort
import torch

from beautystudio.frequency import FrequencyModel, MODEL_SHA256
from beautystudio.imaging import load_rgb, pad_tile, sample_max
from beautystudio.model_store import digest
from training.frequency_export import load_network

SOURCE_HASHES = {
    "models-adjuster.py": "4b584599a07b3ec7d44909a34d302bd7fa0f3dd75e603a2ffdea33245e3d09ec",
    "models-smoother.py": "ff7b752dade3371e69678f2fdfeaeb1dcf9bcc5751b35946445d483c64a5c4e2",
}


def reference(directory):
    # These are the exact reviewed upstream inference files, not user Python/config.
    for name, sha in SOURCE_HASHES.items():
        if digest(directory / name) != sha:
            raise ValueError("Refuse to execute changed upstream source.")
    stub = ModuleType("cc_torch")

    def unused(*args):
        raise RuntimeError("Component-drop path is outside this raw-mask comparison.")

    stub.connected_components_labeling = unused
    previous = sys.modules.get("cc_torch")
    sys.modules["cc_torch"] = stub
    try:
        modules = []
        for i, name in enumerate(SOURCE_HASHES):
            spec = importlib.util.spec_from_file_location(
                "_bsa_frequency_reference_" + str(i), directory / name
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            modules.append(module)
        with contextlib.redirect_stdout(io.StringIO()):
            adjuster, smoother = modules[0].Adjuster().eval(), modules[1].Smoother().eval()
        adjuster.load_state_dict(
            torch.load(
                directory / "checkpoints-adjuster.pth", map_location="cpu", weights_only=True
            )["icnn"],
            strict=True,
        )
        smoother.load_state_dict(
            torch.load(
                directory / "checkpoints-smoother.pth", map_location="cpu", weights_only=True
            )["model"],
            strict=True,
        )
        return adjuster, smoother
    finally:
        if previous is None:
            del sys.modules["cc_torch"]
        else:
            sys.modules["cc_torch"] = previous


def verify(args):
    torch.set_num_threads(4)
    port = load_network(args.source)
    adjuster, smoother = reference(args.source)
    cpu, auto = FrequencyModel(args.model_dir, "cpu"), FrequencyModel(args.model_dir, "auto")
    source_sha = digest(args.input)
    source = load_rgb(args.input)[0]
    x, y = args.origin
    if not 0 <= x < source.shape[1] or not 0 <= y < source.shape[0]:
        raise ValueError("Tile origin is outside source.")
    image = pad_tile(source, x, y)
    tensor = torch.from_numpy(
        np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32) / sample_max(image)
    )
    args.output.mkdir(parents=True, exist_ok=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.enable_mem_pattern = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_profiling = True
    options.profile_file_prefix = str(args.output / "execution")
    profiler = ort.InferenceSession(str(cpu.path), options, providers=auto.session.get_providers())
    rows = []
    try:
        with torch.inference_mode():
            for value in (0.2, 0.5, 0.9, 1.0):
                level = torch.tensor([value], dtype=torch.float32)
                original_edges = adjuster(tensor, level)
                original_base = smoother(tensor, original_edges)
                adapted_base, adapted_edges = port(tensor, level)
                reference_error = max(
                    float((original_base - adapted_base).abs().max()),
                    float((original_edges - adapted_edges).abs().max()),
                )
                expected, expected_edges = cpu.predict_tile(image, value)
                actual, actual_edges = auto.predict_tile(image, value)
                torch_error = max(
                    float(np.abs(adapted_base[0].numpy().transpose(1, 2, 0) - expected).max()),
                    float(np.abs(adapted_edges[0, 0].numpy() - expected_edges).max()),
                )
                device_error = max(
                    float(np.abs(expected - actual).max()),
                    float(np.abs(expected_edges - actual_edges).max()),
                )
                if reference_error > 1e-7 or torch_error > 0.001 or device_error > 0.001:
                    raise ValueError("Frequency transfer/runtime tolerance exceeded.")
                profiler.run(None, {"image": tensor.numpy(), "level": level.numpy()})
                rows.append(
                    {
                        "level": value,
                        "upstream_port_max_error": reference_error,
                        "torch_onnx_max_error": torch_error,
                        "cpu_directml_max_error": device_error,
                        "cpu_base_range": [float(expected.min()), float(expected.max())],
                    }
                )
        events = json.loads(Path(profiler.end_profiling()).read_text(encoding="utf-8"))
        providers = Counter(
            e.get("args", {}).get("provider")
            for e in events
            if e.get("cat") == "Node" and e.get("args", {}).get("provider")
        )
        fallback = "DirectML unavailable"
        if "DmlExecutionProvider" in auto.session.get_providers():

            class FailedSession:
                def get_providers(self):
                    return ["DmlExecutionProvider", "CPUExecutionProvider"]

                def run(self, *args):
                    raise RuntimeError("simulated GPU failure")

            auto.session = FailedSession()
            recovered, recovered_edges = auto.predict_tile(image, 1.0)
            if not np.array_equal(recovered, expected) or not np.array_equal(
                recovered_edges, expected_edges
            ):
                raise ValueError("CPU recovery differed from CPU reference.")
            fallback = "simulated GPU failure recovered exact CPU outputs"
        if digest(args.input) != source_sha:
            raise ValueError("Source file changed.")
        report = {
            "protocol": "frequency-reference-runtime-v1",
            "source_sha256": source_sha,
            "origin": [x, y],
            "model_sha256": MODEL_SHA256,
            "source_hashes": SOURCE_HASHES,
            "strict_state_entries": 537,
            "cases": rows,
            "profile_node_events_by_provider": dict(providers),
            "fallback": fallback,
            "component_drop_executed": False,
            "source_unchanged": True,
            "professional_quality_verified": False,
        }
        (args.output / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )
        print(json.dumps(report))
    finally:
        cpu.close()
        auto.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--origin", type=int, nargs=2, default=[0, 0])
    parser.add_argument("--output", type=Path, required=True)
    verify(parser.parse_args())
