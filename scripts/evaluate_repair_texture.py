"""Audit matched restoration continuations, selected weights and predeclared flat controls."""
import argparse
import json
import os

import numpy as np
import onnxruntime as ort
from PIL import Image
import torch

from beautystudio.engines import HealEngine
from beautystudio.gpu_model import directml_model
from beautystudio.model_store import ROOT, digest, model_path
from scripts.evaluate_local_repair import BASELINE, aggregate, cases
from training.local_repair import LocalRepairNet, observations
from training.repair_data import make_holes
from training.train_local_repair import OUTPUT as PARENT, tensors
from training.train_repair_texture import OUTPUT as TRAINING, PLAN as TRAIN_PLAN, checked_plan

PLAN = ROOT / "data/examples/native-repair-texture-evaluation-plan-v1.json"
OUTPUT = ROOT / ".artifacts/native-repair-texture-evaluation-v1"
SUMMARY = ROOT / "docs/results/native-repair-texture-v1.json"


def selections(report):
    result = []
    for variant in report["variants"]:
        steps = {}
        for key in ("best_rgb_step", "best_texture_step", "quality_selected_step"):
            step = variant[key]
            if step is not None:
                steps.setdefault(step, []).append(key)
        for step, selectors in steps.items():
            record = next(row for row in variant["history"] if row["step"] == step)
            result.append({"name": f'{variant["name"]}-{step:06d}', "variant": variant["name"],
                           "step": step, "selectors": selectors, "checkpoint": record["checkpoint"],
                           "checkpoint_sha256": record["checkpoint_sha256"]})
    return result


def prepare():
    training_plan, _, _ = checked_plan()
    report = json.loads((TRAINING / "report.json").read_text(encoding="utf-8"))
    assert report["completed"] and report["matched_initial_validation"] and report["matched_recorded_batches"]
    assert report["variants"][0]["training_stream_sha256"] == report["variants"][1]["training_stream_sha256"]
    result = {"protocol": "native-repair-texture-evaluation-v1", "training_plan_sha256": digest(TRAIN_PLAN),
              "training_report_sha256": digest(TRAINING / "report.json"), "selections": selections(report),
              "flat_controls": training_plan["flat_controls"], "gates": training_plan["gates"],
              "baseline_report_sha256": digest(BASELINE / "report.json"),
              "lama_model_sha256": digest(directml_model(model_path("heal"))),
              "code_sha256": {name: digest(ROOT / name) for name in ("scripts/evaluate_repair_texture.py", "training/repair_candidate.py")},
              "comparison": "192 reused validation masks; separate source-only inference; independent NumPy RGB8 metrics; 18 predeclared flat controls per selection and parent/LaMa.",
              "limitations": training_plan["limitations"], "production_enabled": False}
    with PLAN.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN), "selections": result["selections"]}))


def checked():
    training_plan, _, manifest = checked_plan()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    assert digest(TRAIN_PLAN) == plan["training_plan_sha256"]
    assert digest(TRAINING / "report.json") == plan["training_report_sha256"]
    assert digest(BASELINE / "report.json") == plan["baseline_report_sha256"]
    for name, checksum in plan["code_sha256"].items():
        assert digest(ROOT / name) == checksum
    return plan, training_plan, manifest


def equal_state(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal_state(a[key], b[key]) for key in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal_state(x, y) for x, y in zip(a, b))
    return a == b


def flat_cases(spec):
    for index, colour in enumerate(spec["colours"]):
        image = np.full((512, 512, 3), colour, dtype=np.uint8)
        for radius in spec["radii"]:
            mask, _ = make_holes(np.ones((512, 512), dtype=bool), np.random.default_rng(0),
                              radius=radius, centers=spec["centers_xy"])
            yield f"flat-{index + 1}-r{radius}", colour, radius, image, mask


def write_result(folder, identifier, radius, source, holes, result):
    path = folder / identifier / f"{radius}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(result).save(path)
    metrics = observations(source, result, holes)
    assert metrics["outside_max_rgb8"] == 0
    metrics["missing_max_rgb8"] = int(np.abs(result.astype(np.int16) - source)[holes].max())
    return {"id": identifier, "radius": radius, "path": path.relative_to(OUTPUT).as_posix(),
            "result_sha256": digest(path), "metrics": metrics}


def run():
    plan, training_plan, manifest = checked()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    trained = json.loads((TRAINING / "report.json").read_text(encoding="utf-8"))
    torch.backends.cudnn.allow_tf32 = trained["cudnn_allow_tf32"]
    verified = 0
    for variant in trained["variants"]:
        for record in variant["history"]:
            assert digest(TRAINING / variant["name"] / record["checkpoint"]) == record["checkpoint_sha256"]
            verified += 1
    parent = torch.load(PARENT / training_plan["initial_checkpoint"], map_location="cpu", weights_only=True)
    for variant in trained["variants"]:
        initial = torch.load(TRAINING / variant["name"] / "checkpoint-000000.pt", map_location="cpu", weights_only=True)
        for key in ("model", "optimizer", "numpy_rng", "torch_rng", "cuda_rng"):
            assert equal_state(parent[key], initial[key]), key
    OUTPUT.mkdir(exist_ok=False)
    report = {"completed": False, "plan_sha256": digest(PLAN), "training_report_sha256": digest(TRAINING / "report.json"),
              "verified_checkpoints": verified, "identical_parent_initialization_and_optimizer_rngs": True,
              "identical_training_stream_sha256": trained["variants"][0]["training_stream_sha256"],
              "selections": [], "flat_controls": [], "cpu_replays": [], "production_enabled": False,
              "professional_quality_verified": False, "reserved_test_images_opened": False}
    validation = list(cases(manifest))
    baseline = json.loads((BASELINE / "report.json").read_text(encoding="utf-8"))["variants"]
    for selection in plan["selections"]:
        checkpoint = TRAINING / selection["variant"] / selection["checkpoint"]
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = LocalRepairNet().cuda().eval()
        model.load_state_dict(state["model"], strict=True)
        reference = next(row for v in trained["variants"] if v["name"] == selection["variant"] for row in v["history"] if row["step"] == selection["step"])
        old_rows = {(row["id"], row["radius"]): row for row in reference["validation"]["rows"]}
        rows, replay, metric_delta, identity_count = [], [], 0., 0
        seen = set()
        with torch.inference_mode():
            for index, (row, case, source, holes) in enumerate(validation):
                image, mask = tensors(source, holes, "cuda")
                raw = model(image, mask)[0].permute(1, 2, 0).cpu().numpy()
                result = np.rint(raw * 255).astype(np.uint8)
                saved = write_result(OUTPUT / selection["name"], row["id"], case["radius"], source, holes, result)
                old = old_rows[(row["id"], case["radius"])]
                for key in ("missing_mae_rgb8", "gradient_error_rgb8", "gradient_energy_ratio"):
                    metric_delta = max(metric_delta, abs(saved["metrics"][key] - old[key]))
                assert metric_delta < 1e-4, metric_delta
                rows.append(saved)
                if row["id"] not in seen:
                    assert torch.equal(model(image, torch.zeros_like(mask)), image)
                    seen.add(row["id"])
                    identity_count += 1
                if index in (0, 2, 189, 191):
                    replay.append((row["id"], case["radius"], source, holes, raw))
            flat_rows = []
            for identifier, colour, radius, source, holes in flat_cases(plan["flat_controls"]):
                image, mask = tensors(source, holes, "cuda")
                result = np.rint(model(image, mask)[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                flat_rows.append({"colour": colour, **write_result(OUTPUT / selection["name"], identifier, radius, source, holes, result)})
        model.cpu()
        with torch.inference_mode():
            for identifier, radius, source, holes, raw in replay:
                image, mask = tensors(source, holes, "cpu")
                cpu = model(image, mask)[0].permute(1, 2, 0).numpy()
                delta = float(np.abs(raw - cpu).max())
                assert delta < 1 / 255, delta
                report["cpu_replays"].append({"name": selection["name"], "id": identifier, "radius": radius, "max_abs": delta})
        groups = aggregate(rows)
        gates = plan["gates"]
        for radius, group in groups.items():
            group["passed"] = (group["missing_mae_rgb8"] <= baseline[radius]["missing_mae_rgb8"] * gates["each_radius_mae_ratio_max"]
                               and group["gradient_error_rgb8"] <= baseline[radius]["gradient_error_rgb8"] * gates["each_radius_gradient_error_ratio_max"]
                               and gates["each_radius_gradient_energy_ratio_min"] <= group["gradient_energy_ratio"] <= gates["each_radius_gradient_energy_ratio_max"])
        report["selections"].append({**selection, "radii": groups, "rows": rows, "zero_mask_identity_controls": identity_count,
                                     "training_numpy_metrics_max_abs": metric_delta, "all_radius_gates_passed": all(row["passed"] for row in groups.values())})
        report["flat_controls"].append({"name": selection["name"], "rows": flat_rows})
        (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({"name": selection["name"], "radii": groups, "metric_delta": metric_delta}), flush=True)
        model = None
        torch.cuda.empty_cache()
    model = LocalRepairNet().cuda().eval()
    model.load_state_dict(parent["model"], strict=True)
    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.intra_op_num_threads = 2
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    lama_path = directml_model(model_path("heal"))
    assert digest(lama_path) == plan["lama_model_sha256"]
    engine = HealEngine(device="auto")
    engine.runner = ort.InferenceSession(str(lama_path), sess_options=options, providers=["DmlExecutionProvider", "CPUExecutionProvider"])
    with torch.inference_mode():
        for name in ("parent-006000", "lama"):
            rows = []
            for identifier, colour, radius, source, holes in flat_cases(plan["flat_controls"]):
                if name == "lama":
                    visible = source.copy()
                    visible[holes] = 0
                    raw = engine.predict_tile(visible, holes.astype(np.uint8) * 255)
                    result = source.copy()
                    result[holes] = raw[holes]
                else:
                    image, mask = tensors(source, holes, "cuda")
                    result = np.rint(model(image, mask)[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                rows.append({"colour": colour, **write_result(OUTPUT / name, identifier, radius, source, holes, result)})
            report["flat_controls"].append({"name": name, "rows": rows})
    report["flat_lama_fallback"] = engine.fallback
    report["completed"] = True
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {**report, "report_sha256": digest(OUTPUT / "report.json"), "training": [
        {**variant, "history": [{key: value for key, value in row.items() if key != "validation"} | {
            "validation": {key: value for key, value in row["validation"].items() if key != "rows"}} for row in variant["history"]]}
        for variant in trained["variants"]]}
    with SUMMARY.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps({"completed": True, "summary_sha256": digest(SUMMARY)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    prepare() if parser.parse_args().action == "prepare" else run()
