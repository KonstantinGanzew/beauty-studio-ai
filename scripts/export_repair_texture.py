"""Export each selected continuation checkpoint and check actual ONNX CPU/DirectML execution."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import onnx
import torch

from beautystudio.model_store import ROOT, digest
from scripts.evaluate_local_repair import cases
from scripts.evaluate_repair_texture import PLAN, SUMMARY, TRAINING, checked
from training.local_repair import ARCHITECTURE, LocalRepairNet
from training.repair_candidate import RepairCandidate


def run():
    plan, _, manifest = checked()
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert summary["completed"] and summary["plan_sha256"] == digest(PLAN)
    torch.set_num_threads(2)
    directory = ROOT / ".artifacts/native-repair-texture-probes-v1"
    directory.mkdir(exist_ok=False)
    report = {"completed": False, "summary_sha256": digest(SUMMARY), "selections": [],
              "code_sha256": digest(ROOT / "scripts/export_repair_texture.py"),
              "production_enabled": False, "professional_quality_verified": False}
    validation = list(cases(manifest))
    for selection in plan["selections"]:
        checkpoint = TRAINING / selection["variant"] / selection["checkpoint"]
        assert digest(checkpoint) == selection["checkpoint_sha256"]
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = LocalRepairNet().eval()
        model.load_state_dict(state["model"], strict=True)
        destination = TRAINING / selection["variant"] / f'onnx-{selection["step"]:06d}'
        destination.mkdir(exist_ok=False)
        path = destination / "model.onnx"
        torch.onnx.export(model, (torch.zeros(1, 3, 128, 128), torch.zeros(1, 1, 128, 128)), str(path),
                          input_names=["image", "holes"], output_names=["restored"], opset_version=17,
                          dynamic_axes={name: {0: "batch", 2: "height", 3: "width"} for name in ("image", "holes", "restored")},
                          dynamo=False)
        graph = onnx.load(path)
        onnx.checker.check_model(graph)
        assert not graph.functions and not any(weight.external_data for weight in graph.graph.initializer)
        assert all(node.domain in ("", "ai.onnx") for node in graph.graph.node)
        card = {"architecture": ARCHITECTURE, "onnx_sha256": digest(path), **selection,
                "training_report_sha256": plan["training_report_sha256"], "evaluation_plan_sha256": digest(PLAN),
                "training_data": manifest["dataset"], "input": "Float32 NCHW RGB 0..1 and binary holes; hidden RGB zeroed inside graph.",
                "output": "Float32 NCHW RGB; exact outside holes.", "supported_probe_shapes": [128, 512],
                "code_license": "MIT", "weights_in_source_archive": False, "production_enabled": False,
                "professional_quality_verified": False, "exporter_sha256": report["code_sha256"],
                "adapter_sha256": digest(ROOT / "training/repair_candidate.py")}
        (destination / "model.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
        cpu = RepairCandidate(destination, "cpu")
        gpu = RepairCandidate(destination, "dml", profile_prefix=directory / selection["name"])
        assert gpu.device == "dml"
        checks = []
        for row, case, source, mask in (validation[2], validation[-1]):
            for side in (128, 512):
                cx, cy = case["centers_xy"][0]
                x, y = int(np.clip(cx - side // 2, 0, 512 - side)), int(np.clip(cy - side // 2, 0, 512 - side))
                rgb = source[y:y + side, x:x + side].astype(np.float32) / 255
                holes = mask[y:y + side, x:x + side].astype(np.float32)
                assert holes.any()
                with torch.inference_mode():
                    reference = model(torch.from_numpy(rgb.transpose(2, 0, 1)[None]), torch.from_numpy(holes[None, None]))[0].permute(1, 2, 0).numpy()
                a, b = cpu.predict(rgb, holes), gpu.predict(rgb, holes)
                altered = rgb.copy()
                altered[holes > 0] = 1 - altered[holes > 0]
                values = {"id": row["id"], "side": side, "hidden_pixels": int(holes.sum()),
                          "torch_onnx_cpu_max_abs": float(np.abs(reference - a).max()), "cpu_dml_max_abs": float(np.abs(a - b).max()),
                          "gpu_repeat_max_abs": float(np.abs(gpu.predict(rgb, holes) - b).max()),
                          "hidden_rgb_leak_max_abs": float(np.abs(gpu.predict(altered, holes) - b).max()),
                          "zero_mask_max_abs": float(np.abs(gpu.predict(rgb, np.zeros_like(holes)) - rgb).max())}
                assert max(values[key] for key in ("torch_onnx_cpu_max_abs", "cpu_dml_max_abs")) < 1 / 255
                assert values["gpu_repeat_max_abs"] == values["hidden_rgb_leak_max_abs"] == values["zero_mask_max_abs"] == 0
                assert np.array_equal(a[holes == 0], rgb[holes == 0]) and np.array_equal(b[holes == 0], rgb[holes == 0])
                checks.append(values)
        def controlled_failure(feeds):
            raise RuntimeError("Controlled GPU failure for CPU recovery validation")
        gpu._run = controlled_failure
        assert np.array_equal(gpu.predict(rgb, holes), a) and gpu.device == "cpu"
        cpu.close()
        gpu.close()
        providers = Counter()
        profiles = []
        for filename in gpu.profile_paths:
            profile = Path(filename)
            profiles.append({"path": profile.name, "sha256": digest(profile)})
            for event in json.loads(profile.read_text(encoding="utf-8")):
                provider = event.get("args", {}).get("provider")
                if provider:
                    providers[provider] += 1
        assert providers["DmlExecutionProvider"] > 0
        report["selections"].append({"name": selection["name"], "card_sha256": digest(destination / "model.json"),
                                     "onnx_sha256": digest(path), "checks": checks, "fresh_cpu_recovery_exact": True,
                                     "provider_kernel_events": dict(providers), "profiles": profiles})
        (directory / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({"name": selection["name"], "onnx_sha256": digest(path), "providers": dict(providers)}), flush=True)
    report["completed"] = True
    (directory / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (ROOT / "docs/results/native-repair-texture-probes-v1.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)


if __name__ == "__main__":
    run()
