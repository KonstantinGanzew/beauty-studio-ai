"""Compare learned native missing-pixel reconstruction with the existing LaMa restorer."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
import torch

from beautystudio.engines import HealEngine
from beautystudio.gpu_model import directml_model
from beautystudio.model_store import ROOT, digest, model_path
from scripts.prepare_local_repair import SOURCE, SOURCE_SHA
from training.data import local_path, read_rgb
from training.local_repair import LocalRepairNet, observations
from training.train_local_repair import DATA, PLAN as TRAIN_PLAN, OUTPUT as TRAIN_OUTPUT, checked_plan, load_data, tensors

PLAN = ROOT / "data/examples/native-repair-evaluation-plan-v1.json"
BASELINE = ROOT / ".artifacts/native-repair-baseline-v1"
OUTPUT = ROOT / ".artifacts/native-repair-evaluation-v1"


def prepare():
    plan, _ = checked_plan()
    original = model_path("heal")
    compatible = directml_model(original)
    result = {"protocol": "native-repair-evaluation-v1", "training_plan_sha256": digest(TRAIN_PLAN),
              "data_manifest_sha256": plan["data_manifest_sha256"], "original_heal_sha256": digest(original),
              "directml_heal_sha256": digest(compatible), "model_manifest_sha256": digest(ROOT / "models/manifest.json"),
              "contexts": "Both models receive the same native 512x512 crop and zeroed hidden RGB. No resizing.",
              "cases": 192, "source_patches": 64, "subject_ids": 32, "hole_radii": [3, 6, 12],
              "gates": plan["comparison_gates"], "baseline_provider": "DirectML with CPU fallback",
              "checkpoint_selection": plan["selection"], "production_enabled": False,
              "code_sha256": {name: digest(ROOT / name) for name in (
                  "scripts/evaluate_local_repair.py", "training/local_repair.py", "beautystudio/engines.py", "beautystudio/gpu_model.py")},
              "limitations": plan["limitations"]}
    if PLAN.exists():
        if json.loads(PLAN.read_text(encoding="utf-8")) != result:
            raise ValueError("Evaluation plan differs.")
    else:
        with PLAN.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN)}))


def checked_evaluation():
    _, manifest = checked_plan()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    assert digest(TRAIN_PLAN) == plan["training_plan_sha256"] and digest(DATA / "manifest.json") == plan["data_manifest_sha256"]
    assert digest(model_path("heal")) == plan["original_heal_sha256"]
    assert digest(ROOT / "models/manifest.json") == plan["model_manifest_sha256"]
    for path, checksum in plan["code_sha256"].items():
        assert digest(ROOT / path) == checksum
    return plan, manifest


def cases(manifest):
    for row in manifest["samples"]:
        if row["split"] != "val":
            continue
        path = local_path(DATA, row["target"])
        assert digest(path) == row["target_sha256"]
        source = read_rgb(path)
        for case in row["cases"]:
            path = local_path(DATA, case["mask"])
            assert digest(path) == case["mask_sha256"]
            yield row, case, source, np.asarray(Image.open(path)) > 0


def aggregate(rows):
    result = {}
    for radius in (3, 6, 12):
        selected = [row["metrics"] for row in rows if row["radius"] == radius]
        assert len(selected) == 64
        result[str(radius)] = {key: float(np.mean([row[key] for row in selected])) for key in (
            "missing_mae_rgb8", "gradient_error_rgb8", "target_gradient_rgb8", "result_gradient_rgb8", "gradient_energy_ratio")}
        result[str(radius)]["outside_max_rgb8"] = max(row["outside_max_rgb8"] for row in selected)
    return result


def baseline():
    plan, manifest = checked_evaluation()
    BASELINE.mkdir(parents=True, exist_ok=False)
    options = ort.SessionOptions()
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_mem_pattern = False
    options.intra_op_num_threads = 2
    options.enable_profiling = True
    options.profile_file_prefix = str(BASELINE / "onnx")
    compatible = directml_model(model_path("heal"))
    assert digest(compatible) == plan["directml_heal_sha256"]
    engine = HealEngine(device="auto")
    engine.runner = ort.InferenceSession(str(compatible), sess_options=options, providers=["DmlExecutionProvider", "CPUExecutionProvider"])
    profiled = engine.runner
    inputs = {item.name: item.shape[1:] for item in engine.runner.get_inputs()}
    assert inputs == {"image": [3, 512, 512], "mask": [1, 512, 512]}
    report = {"plan_sha256": digest(PLAN), "completed": False, "rows": [], "production_enabled": False}
    for index, (row, case, source, holes) in enumerate(cases(manifest)):
        visible = source.copy()
        visible[holes] = 0
        raw = engine.predict_tile(visible, holes.astype(np.uint8) * 255)
        result = source.copy()
        result[holes] = raw[holes]
        folder = BASELINE / row["id"]
        folder.mkdir(exist_ok=True)
        path = folder / f'{case["radius"]}.png'
        Image.fromarray(result).save(path)
        report["rows"].append({"id": row["id"], "radius": case["radius"], "result_sha256": digest(path),
                               "metrics": observations(source, result, holes)})
        if (index + 1) % 24 == 0:
            print(json.dumps({"baseline_cases": index + 1}), flush=True)
            (BASELINE / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    profile = profiled.end_profiling()
    providers = Counter(event.get("args", {}).get("provider") for event in json.loads(Path(profile).read_text(encoding="utf-8")))
    report.update(completed=True, variants=aggregate(report["rows"]), fallback=engine.fallback,
                  provider_kernel_events={key: count for key, count in providers.items() if key},
                  profile_sha256=digest(Path(profile)), profile_path=Path(profile).name)
    assert report["provider_kernel_events"].get("DmlExecutionProvider", 0) > 0
    (BASELINE / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"completed": True, "baseline": report["variants"], "report_sha256": digest(BASELINE / "report.json")}))


def candidate():
    plan, manifest = checked_evaluation()
    torch.set_num_threads(2)
    training = json.loads((TRAIN_OUTPUT / "report.json").read_text(encoding="utf-8"))
    assert training["completed"] and training["plan_sha256"] == digest(TRAIN_PLAN)
    checkpoint = TRAIN_OUTPUT / training["best_checkpoint"]
    assert digest(checkpoint) == training["best_checkpoint_sha256"]
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = LocalRepairNet().cuda().eval()
    model.load_state_dict(state["model"], strict=True)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    report = {"plan_sha256": digest(PLAN), "completed": False, "rows": [], "production_enabled": False,
              "training_report_sha256": digest(TRAIN_OUTPUT / "report.json"), "checkpoint_sha256": digest(checkpoint),
              "selected_step": state["step"], "identity_controls": 0}
    seen = set()
    with torch.inference_mode():
        for row, case, source, holes in cases(manifest):
            image, mask = tensors(source, holes, "cuda")
            raw = model(image * (1 - mask), mask).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
            result = np.rint(raw * 255).astype(np.uint8)
            assert np.array_equal(result[~holes], source[~holes])
            folder = OUTPUT / row["id"]
            folder.mkdir(exist_ok=True)
            path = folder / f'{case["radius"]}.png'
            Image.fromarray(result).save(path)
            np.save(path.with_suffix(".npy"), raw, allow_pickle=False)
            report["rows"].append({"id": row["id"], "radius": case["radius"], "result_sha256": digest(path),
                                   "raw_sha256": digest(path.with_suffix(".npy")), "metrics": observations(source, result, holes)})
            if row["id"] not in seen:
                identity = model(image, torch.zeros_like(mask))
                assert torch.equal(identity, image)
                report["identity_controls"] += 1
                seen.add(row["id"])
    report.update(completed=True, variants=aggregate(report["rows"]))
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"completed": True, "candidate": report["variants"], "report_sha256": digest(OUTPUT / "report.json")}))


def summarize():
    plan, manifest = checked_evaluation()
    reports = {}
    for name, folder in (("lama", BASELINE), ("learned", OUTPUT)):
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        assert report["completed"] and report["plan_sha256"] == digest(PLAN) and len(report["rows"]) == plan["cases"]
        for record, (row, case, source, holes) in zip(report["rows"], cases(manifest), strict=True):
            assert (record["id"], record["radius"]) == (row["id"], case["radius"])
            path = folder / row["id"] / f'{case["radius"]}.png'
            assert digest(path) == record["result_sha256"]
            result = read_rgb(path)
            assert observations(source, result, holes) == record["metrics"]
            if name == "learned":
                assert digest(path.with_suffix(".npy")) == record["raw_sha256"]
                raw = np.load(path.with_suffix(".npy"), allow_pickle=False)
                assert np.array_equal(np.rint(raw * 255).astype(np.uint8), result)
        assert aggregate(report["rows"]) == report["variants"]
        reports[name] = {**report, "report_sha256": digest(folder / "report.json")}
    training = json.loads((TRAIN_OUTPUT / "report.json").read_text(encoding="utf-8"))
    assert digest(TRAIN_OUTPUT / "report.json") == reports["learned"]["training_report_sha256"]
    assert training["best_step"] == min(training["history"], key=lambda row: row["validation"]["mean_missing_mae_rgb8"])["step"]
    for row in training["history"]:
        assert digest(TRAIN_OUTPUT / row["checkpoint"]) == row["checkpoint_sha256"]
    # Verify original native crops against the public source files, without reading test images.
    assert digest(SOURCE) == SOURCE_SHA
    sources = json.loads(SOURCE.read_text(encoding="utf-8"))
    indexed = {row["id"]: row for row in sources["samples"] if row["split"] in ("train", "val")}
    originals = {}
    for row in manifest["samples"]:
        info = indexed[row["source_id"]]
        if info["id"] not in originals:
            path = local_path(SOURCE.parent, info["image"])
            assert digest(path) == info["image_sha256"]
            annotation_path = local_path(SOURCE.parent, info["annotation"])
            assert digest(annotation_path) == info["annotation_sha256"]
            originals = {info["id"]: (read_rgb(path), np.asarray(Image.open(annotation_path)) == 2)}
        original, skin = originals[info["id"]]
        x, y = row["origin_xy"]
        assert np.array_equal(read_rgb(local_path(DATA, row["target"])), original[y:y + row["size"], x:x + row["size"]])
        assert np.array_equal(np.asarray(Image.open(local_path(DATA, row["skin"]))) > 0, skin[y:y + row["size"], x:x + row["size"]])
    comparisons = []
    for radius in (3, 6, 12):
        a, b = (reports[name]["variants"][str(radius)] for name in ("lama", "learned"))
        mae_ratio, gradient_ratio = b["missing_mae_rgb8"] / a["missing_mae_rgb8"], b["gradient_error_rgb8"] / a["gradient_error_rgb8"]
        passed = (mae_ratio <= plan["gates"]["each_radius_mae_ratio_max"]
                  and gradient_ratio <= plan["gates"]["each_radius_gradient_error_ratio_max"]
                  and plan["gates"]["each_radius_gradient_energy_ratio_min"] <= b["gradient_energy_ratio"] <= plan["gates"]["each_radius_gradient_energy_ratio_max"]
                  and b["outside_max_rgb8"] == 0)
        comparisons.append({"radius": radius, "missing_mae_ratio_to_lama": mae_ratio,
                            "gradient_error_ratio_to_lama": gradient_ratio, "learned_gradient_energy_ratio": b["gradient_energy_ratio"], "passed": passed})
    # Recompute four selected outputs on fresh CPU Torch, spanning first/last case and small/large holes.
    checkpoint = TRAIN_OUTPUT / training["best_checkpoint"]
    model = LocalRepairNet().eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"], strict=True)
    torch.set_num_threads(2)
    _, validation = load_data(manifest)
    replays = []
    with torch.inference_mode():
        for index in (0, 2, len(validation) - 3, len(validation) - 1):
            identifier, radius, source, holes = validation[index]
            image, mask = tensors(source, holes, "cpu")
            cpu = model(image, mask).clamp(0, 1)[0].permute(1, 2, 0).numpy()
            gpu = np.load(OUTPUT / identifier / f"{radius}.npy", allow_pickle=False)
            difference = float(np.abs(cpu - gpu).max())
            assert difference <= 1 / 255
            replays.append({"id": identifier, "radius": radius, "cpu_cuda_max_abs": difference})
    result = {"plan_sha256": digest(PLAN), "completed": True, "training": training, "reports": reports,
              "comparisons": comparisons, "cpu_replays": replays, "verified_native_crops": len(manifest["samples"]),
              "verified_compositions": 384, "all_comparison_gates_passed": all(row["passed"] for row in comparisons),
              "professional_quality_verified": False, "production_enabled": False, "reserved_test_images_opened": False}
    path = ROOT / "docs/results/native-repair-v1.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({"completed": True, "comparisons": comparisons, "summary_sha256": digest(path)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "baseline", "candidate", "summarize"))
    {"prepare": prepare, "baseline": baseline, "candidate": candidate, "summarize": summarize}[parser.parse_args().action]()
