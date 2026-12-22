"""Inspect four pinned graphs and measure real CPU/DirectML behavior on a public face crop."""
import json
import time
from collections import Counter

import numpy as np
import onnx
from PIL import Image

from beautystudio.model_store import ROOT, digest
from training.pixelmaster_candidate import CHANNELS, PixelMasterCandidate, compose


def probe():
    output = ROOT / ".artifacts/pixelmaster-probes-v1"
    output.mkdir(exist_ok=False)
    plan_path = ROOT / "data/examples/intrinsic-field-plan-v1.json"
    if digest(plan_path) != "e1293d612eddca12f06b89e09f855ca20a7b065ddd792c180a8bc3f5e59d9f22":
        raise ValueError("Pinned public crop plan changed.")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    row = sorted((row for row in plan["samples"] if row["split"] == "validation" and row["pair_kind"] == "identity"), key=lambda row: row["id"])[0]
    base = (ROOT / plan["manifest"]).parent
    arrays = {}
    for key in ("image", "editable_mask", "protected_mask"):
        path = base / row[key]
        if digest(path) != row["files_sha256"][key]:
            raise ValueError("Crop or mask changed.")
        arrays[key] = np.asarray(Image.open(path))
    source = arrays["image"]
    rgb = source.astype(np.float32) / 255
    editable = (arrays["editable_mask"] > 0) & (arrays["protected_mask"] == 0)
    report = {"protocol": "pixelmaster-numerical-probes-v1", "completed": False,
              "production_enabled": False, "source_id": row["id"], "source_sha256": row["files_sha256"]["image"],
              "spatial_size": list(source.shape[:2]), "models": [], "professional_quality_test": False}
    for name, channels in CHANNELS.items():
        started = time.perf_counter()
        path = ROOT / f".artifacts/pixelmaster-audit-v1/model/ml/exports/retouch/{name}.onnx"
        graph = onnx.load(path, load_external_data=False)
        if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in graph.graph.initializer):
            raise ValueError("External ONNX tensor files are not allowed.")
        if any(node.domain not in ("", "ai.onnx") for node in graph.graph.node) or graph.functions:
            raise ValueError("Unexpected custom operators or functions.")
        cpu = PixelMasterCandidate(name, "cpu")
        gpu = PixelMasterCandidate(name, "dml", profile_prefix=output / name)
        mask = editable.astype(np.float32) * np.float32(.65) if channels == 4 else None
        a = cpu.predict(rgb, mask)
        b = gpu.predict(rgb, mask)
        repeated = gpu.predict(rgb, mask)
        np.save(output / (name + "-cpu.npy"), a, allow_pickle=False)
        np.save(output / (name + "-dml.npy"), b, allow_pickle=False)
        zero_max = None
        if channels == 4:
            zero = np.zeros(rgb.shape[:2], np.float32)
            zero_max = max(float(np.abs(cpu.predict(rgb, zero) - rgb).max()), float(np.abs(gpu.predict(rgb, zero) - rgb).max()))
        # A controlled execution error must really recreate CPU and rerun inference.
        original_run = gpu._run
        original_device = gpu.device
        def fail_gpu(inputs):
            if gpu.device == "dml":
                raise RuntimeError("Controlled DirectML execution failure")
            return original_run(inputs)
        gpu._run = fail_gpu
        recovered = gpu.predict(rgb, mask)
        recovery_max = float(np.abs(recovered - a).max())
        raw8 = np.rint(np.clip(a, 0, 1) * 255).astype(np.uint8)
        result8 = compose(source, a, editable)
        source16 = source.astype(np.uint16) * 257
        source16 = np.minimum(source16.astype(np.uint32) + 37, 65535).astype(np.uint16)
        result16 = compose(source16, a, editable, .5)
        controls = {"strength_zero_exact_8": bool(np.array_equal(compose(source, a, editable, 0), source)),
                    "strength_zero_exact_16": bool(np.array_equal(compose(source16, a, editable, 0), source16)),
                    "outside_exact_8": bool(np.array_equal(result8[~editable], source[~editable])),
                    "outside_exact_16": bool(np.array_equal(result16[~editable], source16[~editable]))}
        raw_change = np.abs(raw8.astype(np.int16) - source.astype(np.int16))
        cpu.close()
        gpu.close()
        providers = Counter()
        for profile in gpu.profile_paths:
            for event in json.loads(open(profile, encoding="utf-8").read()):
                provider = event.get("args", {}).get("provider")
                if provider:
                    providers[provider] += 1
        metadata = json.loads(path.with_suffix(".onnx.export.json").read_text(encoding="utf-8"))
        split = metadata.get("split_contract", {})
        info = {"model": name, "weight_sha256": digest(path), "ir_version": graph.ir_version,
                "opsets": [{"domain": item.domain, "version": item.version} for item in graph.opset_import],
                "operators": dict(Counter(node.op_type for node in graph.graph.node)),
                "architecture": metadata["architecture"], "input_channels": channels,
                "published_train_count": len(split.get("train", [])), "published_validation_count": len(split.get("val", [])),
                "teacher_manifest_published": False, "provider_kernel_events": dict(providers),
                "initial_device": original_device, "recovery_device": gpu.device, "recovery_reason": gpu.fallback,
                "cpu_dml_max_abs": float(np.abs(a - b).max()), "cpu_dml_mean_abs": float(np.abs(a - b).mean()),
                "dml_repeat_max_abs": float(np.abs(b - repeated).max()), "recovery_cpu_max_abs": recovery_max,
                "zero_mask_max_abs": zero_max, "composition": controls,
                "raw_outside_mean_change_rgb8": float(raw_change[~editable].mean()),
                "raw_editable_mean_change_rgb8": float(raw_change[editable].mean()),
                "seconds": time.perf_counter() - started,
                "cpu_array_sha256": digest(output / (name + "-cpu.npy")), "dml_array_sha256": digest(output / (name + "-dml.npy"))}
        report["models"].append(info)
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({key: info[key] for key in ("model", "initial_device", "cpu_dml_max_abs", "dml_repeat_max_abs", "recovery_cpu_max_abs", "zero_mask_max_abs", "seconds")}), flush=True)
    report["completed"] = True
    report["all_numerical_checks_passed"] = all(
        item["initial_device"] == "dml" and item["provider_kernel_events"].get("DmlExecutionProvider", 0) > 0
        and item["cpu_dml_max_abs"] <= 1 / 255 and item["dml_repeat_max_abs"] == 0
        and item["recovery_device"] == "cpu" and item["recovery_cpu_max_abs"] == 0
        and item["zero_mask_max_abs"] in (None, 0) and all(item["composition"].values()) for item in report["models"])
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    destination = ROOT / "docs/results/pixelmaster-probes-v1.json"
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps({"completed": True, "all_numerical_checks_passed": report["all_numerical_checks_passed"], "summary_sha256": digest(destination)}))


if __name__ == "__main__":
    probe()
