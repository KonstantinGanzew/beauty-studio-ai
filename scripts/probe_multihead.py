"""Real six-output CPU/DirectML, repeat, zero-mask and recovery checks on a native SCIN crop."""
import argparse
import json
from pathlib import Path
from collections import Counter

import numpy as np
import onnx

from beautystudio.model_store import ROOT, digest
from scripts.evaluate_heal_footprint import OUTPUT, checked_plan, context_inputs
from training.data import read_rgb
from training.multihead_candidate import MultiheadCandidate


def probe(output):
    output.mkdir(parents=True, exist_ok=False)
    plan = checked_plan()
    row = next(row for row in plan["samples"] if row["id"] == "scin-0008-native")
    source = read_rgb(ROOT / row["source_image"])
    with np.load(OUTPUT / row["id"] / "source-masks.npz", allow_pickle=False) as masks:
        rgb, mask, offset = context_inputs(source, masks["both"], row, 1024)
    rgb, mask = rgb[256:768, 256:768], mask[256:768, 256:768]
    graph_path = ROOT / ".artifacts/pixelmaster-multihead-v1/blemish_multihead.onnx"
    graph = onnx.load(graph_path, load_external_data=False)
    assert not graph.functions and not any(t.data_location == onnx.TensorProto.EXTERNAL for t in graph.graph.initializer)
    assert all(node.domain in ("", "ai.onnx") for node in graph.graph.node)
    cpu = MultiheadCandidate("cpu")
    gpu = MultiheadCandidate("dml", profile_prefix=output / "onnx")
    a = cpu.predict_all(rgb, mask)
    b = gpu.predict_all(rgb, mask)
    repeat = gpu.predict_all(rgb, mask)
    zero_cpu = cpu.predict_all(rgb, np.zeros_like(mask))
    zero_gpu = gpu.predict_all(rgb, np.zeros_like(mask))
    device = gpu.device
    original = gpu._run
    def fail_gpu(inputs):
        if gpu.device == "dml":
            raise RuntimeError("Controlled DirectML execution failure")
        return original(inputs)
    gpu._run = fail_gpu
    recovered = gpu.predict_all(rgb, mask)
    np.save(output / "cpu.npy", a, allow_pickle=False)
    np.save(output / "dml.npy", b, allow_pickle=False)
    result = {"protocol": "multihead-numerical-probes-v1", "source_id": row["id"], "size": 512,
              "weight_sha256": digest(graph_path), "operators": dict(Counter(node.op_type for node in graph.graph.node)),
              "initial_device": device, "cpu_dml_rgb_max_abs": float(np.abs(a[..., :3] - b[..., :3]).max()),
              "cpu_dml_mask_max_abs": float(np.abs(a[..., 3:] - b[..., 3:]).max()),
              "cpu_dml_mask_threshold_flips": int(np.count_nonzero((a[..., 3:] >= .5) != (b[..., 3:] >= .5))),
              "gpu_repeat_max_abs": float(np.abs(b - repeat).max()), "recovery_cpu_max_abs": float(np.abs(a - recovered).max()),
              "recovery_device": gpu.device, "recovery_reason": gpu.fallback,
              "zero_rgb_max_abs": max(float(np.abs(zero_cpu[..., :3] - rgb).max()), float(np.abs(zero_gpu[..., :3] - rgb).max())),
              "zero_masks_max_abs": max(float(np.abs(zero_cpu[..., 3:]).max()), float(np.abs(zero_gpu[..., 3:]).max())),
              "cpu_sha256": digest(output / "cpu.npy"), "dml_sha256": digest(output / "dml.npy"),
              "professional_quality_verified": False}
    cpu.close()
    gpu.close()
    providers = Counter()
    for path in gpu.profile_paths:
        for event in json.loads(Path(path).read_text(encoding="utf-8")):
            value = event.get("args", {}).get("provider")
            if value:
                providers[value] += 1
    result["provider_kernel_events"] = dict(providers)
    result["code_sha256"] = digest(ROOT / "scripts/probe_multihead.py")
    (output / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "operators"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / ".artifacts/multihead-probes-v1")
    probe(parser.parse_args().output)
