"""Export selected original weights and exercise CPU, DirectML and fallback on real inputs."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import onnx
from PIL import Image
import torch

from beautystudio.model_store import ROOT, digest
from training.data import local_path, read_rgb
from training.local_repair import ARCHITECTURE, LocalRepairNet
from training.repair_candidate import RepairCandidate
from training.train_local_repair import DATA, PLAN, OUTPUT as TRAINING, checked_plan


def export():
    _, manifest = checked_plan()
    report = json.loads((TRAINING / "report.json").read_text(encoding="utf-8"))
    assert report["completed"] and report["plan_sha256"] == digest(PLAN)
    checkpoint = TRAINING / report["best_checkpoint"]
    assert digest(checkpoint) == report["best_checkpoint_sha256"]
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = LocalRepairNet().eval()
    model.load_state_dict(state["model"], strict=True)
    torch.set_num_threads(2)
    destination = TRAINING / "onnx"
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
    card = {"architecture": ARCHITECTURE, "onnx_sha256": digest(path), "checkpoint_sha256": digest(checkpoint),
            "training_plan_sha256": digest(PLAN), "training_report_sha256": digest(TRAINING / "report.json"),
            "selected_step": state["step"], "input": "Float32 NCHW RGB 0..1 and separate binary missing-pixel mask. Hidden RGB is zeroed within the model.",
            "output": "Float32 NCHW restored RGB 0..1; exact identity outside binary holes.",
            "supported_probe_shapes": [128, 512], "code_license": "MIT", "weights_in_source_archive": False,
            "training_data": manifest["dataset"], "production_enabled": False, "professional_quality_verified": False,
            "code_sha256": {name: digest(ROOT / name) for name in ("scripts/export_local_repair.py", "training/repair_candidate.py")}}
    (destination / "model.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    probes = ROOT / ".artifacts/native-repair-probes-v1"
    probes.mkdir(exist_ok=False)
    cpu = RepairCandidate(destination, "cpu")
    gpu = RepairCandidate(destination, "dml", profile_prefix=probes / "onnx")
    assert gpu.device == "dml"
    validation = [row for row in manifest["samples"] if row["split"] == "val"]
    checks = []
    for row in (validation[0], validation[-1]):
        image = read_rgb(local_path(DATA, row["target"])).astype(np.float32) / 255
        mask = (np.asarray(Image.open(local_path(DATA, row["cases"][-1]["mask"]))) > 0).astype(np.float32)
        for side in (128, 512):
            center_x, center_y = row["cases"][-1]["centers_xy"][0]
            left = int(np.clip(center_x - side // 2, 0, 512 - side))
            top = int(np.clip(center_y - side // 2, 0, 512 - side))
            rgb = image[top:top + side, left:left + side].copy()
            holes = mask[top:top + side, left:left + side].copy()
            assert holes.any()
            with torch.inference_mode():
                reference = model(torch.from_numpy(rgb.transpose(2, 0, 1)[None]), torch.from_numpy(holes[None, None]))[0].permute(1, 2, 0).numpy()
            a, b = cpu.predict(rgb, holes), gpu.predict(rgb, holes)
            repeat = gpu.predict(rgb, holes)
            assert np.array_equal(a[holes == 0], rgb[holes == 0]) and np.array_equal(b[holes == 0], rgb[holes == 0])
            altered = rgb.copy()
            altered[holes > 0] = 1 - altered[holes > 0]
            leak = float(np.abs(gpu.predict(altered, holes) - b).max())
            identity = gpu.predict(rgb, np.zeros_like(holes))
            values = {"id": row["id"], "side": side, "hidden_pixels": int(holes.sum()),
                      "torch_onnx_cpu_max_abs": float(np.abs(reference - a).max()), "cpu_dml_max_abs": float(np.abs(a - b).max()),
                      "gpu_repeat_max_abs": float(np.abs(repeat - b).max()), "hidden_rgb_leak_max_abs": leak,
                      "identity_max_abs": float(np.abs(identity - rgb).max())}
            assert max(values[key] for key in ("torch_onnx_cpu_max_abs", "cpu_dml_max_abs")) < 1 / 255
            assert values["gpu_repeat_max_abs"] == leak == values["identity_max_abs"] == 0
            checks.append(values)
    assert sum(row["hidden_pixels"] for row in checks if row["side"] == 512) > 0
    original_run = gpu._run
    def controlled_failure(feeds):
        raise RuntimeError("Controlled GPU failure for fresh CPU recovery probe")
    gpu._run = controlled_failure
    recovered = gpu.predict(rgb, holes)
    assert gpu.device == "cpu" and np.array_equal(recovered, a)
    gpu._run = original_run
    cpu.close()
    gpu.close()
    providers = Counter()
    profiles = []
    for name in gpu.profile_paths:
        profile = Path(name)
        profiles.append({"path": profile.name, "sha256": digest(profile)})
        for event in json.loads(profile.read_text(encoding="utf-8")):
            provider = event.get("args", {}).get("provider")
            if provider:
                providers[provider] += 1
    assert providers["DmlExecutionProvider"] > 0
    result = {"completed": True, "model_card_sha256": digest(destination / "model.json"), "checks": checks,
              "fresh_cpu_recovery_exact": True, "provider_kernel_events": dict(providers), "profiles": profiles,
              "production_enabled": False, "professional_quality_verified": False,
              "code_sha256": digest(ROOT / "scripts/export_local_repair.py")}
    (probes / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (ROOT / "docs/results/native-repair-probes-v1.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({"onnx_sha256": digest(path), "checks": checks, "cpu_recovery": True}))


if __name__ == "__main__":
    export()
