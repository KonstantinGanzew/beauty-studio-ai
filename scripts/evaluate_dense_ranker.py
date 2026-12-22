"""Export dense-adapted rankers and verify full candidate inference in Torch, CPU and DirectML."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np
import onnx
from PIL import Image
import torch

from beautystudio.model_store import ROOT, digest
from scripts.diagnose_repair_transport import OUTPUT as DIAGNOSTIC
from scripts.diagnose_transport_composition import checked as composition_plan
from training.dense_transport import candidates as corrected_groups
from scripts.evaluate_repair_texture import equal_state, flat_cases
from training.focused_transport_ranker import FocusedDonorRanker
from training.repair_transport import compose
from training.train_dense_ranker_v2 import OUTPUT as TRAINING, PLAN as TRAIN_PLAN, PARENT, checked as training_checked
from training.train_dense_ranker_v2 import load_cache, choices_and_scores, measure_dense
from training.train_transport_ranker import reconstruct
from training.transport_focus_candidate import TransportFocusCandidate

PLAN = ROOT / "data/examples/native-dense-ranking-evaluation-plan-v1.json"
OUTPUT = ROOT / ".artifacts/native-dense-ranking-evaluation-v1"
SUMMARY = ROOT / "docs/results/dense-ranking-v1.json"


def prepare():
    training_plan, _ = training_checked(verify_cache=False)
    trained = json.loads((TRAINING / "report.json").read_text(encoding="utf-8"))
    assert trained["completed"] and trained["identical_initial_predictions"] and trained["identical_training_sequences"]
    selected = []
    for variant in trained["variants"]:
        steps = {}
        for key in ("best_step", "quality_selected_step"):
            if variant[key] is not None:
                steps.setdefault(variant[key], []).append(key)
        for step, selectors in steps.items():
            row = next(item for item in variant["history"] if item["step"] == step)
            selected.append({"name": f'{variant["name"]}-{step:06d}', "variant": variant["name"], "architecture": variant["architecture"],
                             "step": step, "selectors": selectors, "checkpoint": row["checkpoint"], "checkpoint_sha256": row["checkpoint_sha256"]})
    plan = {"protocol": "native-dense-ranking-evaluation-v1", "training_plan_sha256": digest(TRAIN_PLAN),
            "training_report_sha256": digest(TRAINING / "report.json"), "selections": selected,
            "gates": training_plan["gates"], "runtime_score_max_abs": .001,
            "runtimes": ["torch-cuda-fp32", "onnx-cpu", "onnx-dml"],
            "secondary_diagnostics": "Per-case maximum and 95th percentile absolute hidden RGB8 channel error; fixed review of worst MAE regressions against LaMa. These do not replace the original radius gates.",
            "code_sha256": {name: digest(ROOT / name) for name in ("scripts/evaluate_dense_ranker.py", "training/transport_focus_candidate.py", "training/transport_candidate.py")},
            "production_enabled": False, "professional_quality_verified": False}
    with PLAN.open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN), "selections": selected}))


def checked(verify_cache=True):
    training_plan, manifest = training_checked(verify_cache=verify_cache)
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    assert digest(TRAIN_PLAN) == plan["training_plan_sha256"] and digest(TRAINING / "report.json") == plan["training_report_sha256"]
    for path, checksum in plan["code_sha256"].items():
        assert digest(ROOT / path) == checksum
    return plan, training_plan, manifest


def verify_initialization(trained, training_plan):
    parent = torch.load(PARENT, map_location="cpu", weights_only=True)
    for variant in trained["variants"]:
        for row in variant["history"]:
            assert digest(TRAINING / variant["name"] / row["checkpoint"]) == row["checkpoint_sha256"]
        state = torch.load(TRAINING / variant["name"] / "checkpoint-000000.pt", map_location="cpu", weights_only=True)
        for key in ("model", "optimizer", "numpy_rng", "torch_rng", "cuda_rng"):
            assert equal_state(parent[key], state[key])


def run():
    plan, training_plan, manifest = checked()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    trained = json.loads((TRAINING / "report.json").read_text(encoding="utf-8"))
    verify_initialization(trained, training_plan)
    a, b = trained["variants"]
    assert a["initial_scores_sha256"] == b["initial_scores_sha256"]
    assert a["training_sequence_sha256"] == b["training_sequence_sha256"] and a["recorded_batches"] == b["recorded_batches"]
    data, labels, feasible, validation = load_cache(manifest)
    baseline = json.loads((DIAGNOSTIC / "report.json").read_text(encoding="utf-8"))["baseline_radii"]
    composition, _ = composition_plan()
    OUTPUT.mkdir(exist_ok=False)
    report = {"completed": False, "plan_sha256": digest(PLAN), "selections": [], "verified_checkpoints": sum(len(v["history"]) for v in trained["variants"]),
              "initial_common_model_optimizer_rngs_verified": True, "initial_predictions_identical": True,
              "training_sequence_sha256": a["training_sequence_sha256"], "recorded_batches_identical": True,
              "production_enabled": False, "professional_quality_verified": False, "reserved_test_images_opened": False}
    try:
        for selection in plan["selections"]:
            checkpoint = TRAINING / selection["variant"] / selection["checkpoint"]
            assert digest(checkpoint) == selection["checkpoint_sha256"]
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model = FocusedDonorRanker().eval()
            model.load_state_dict(state["model"], strict=True)
            destination = TRAINING / selection["variant"] / f'onnx-{selection["step"]:06d}'
            destination.mkdir(exist_ok=False)
            path = destination / "model.onnx"
            torch.onnx.export(model, torch.zeros(3, 9, 48, 48), str(path), input_names=["candidates"], output_names=["scores"],
                              opset_version=17, dynamic_axes={"candidates": {0: "candidates_count"}, "scores": {0: "candidates_count"}}, dynamo=False)
            graph = onnx.load(path)
            onnx.checker.check_model(graph)
            assert not graph.functions and not any(weight.external_data for weight in graph.graph.initializer)
            assert all(node.domain in ("", "ai.onnx") for node in graph.graph.node)
            card = {**selection, "onnx_sha256": digest(path), "training_plan_sha256": digest(TRAIN_PLAN),
                    "evaluation_plan_sha256": digest(PLAN), "parameter_count": sum(p.numel() for p in model.parameters()),
                    "input": "Float32 N,9,48,48 source-only donor inputs; native RGB and binary component/known masks, 0..1.",
                    "output": "Float32 N logits for donor choice. Pixel composition remains classical Dirichlet editing.",
                    "dataset": manifest["dataset"], "code_license": "MIT", "production_enabled": False,
                    "professional_quality_verified": False, "weights_in_source_archive": False,
                    "adapter_sha256": digest(ROOT / "training/transport_focus_candidate.py")}
            (destination / "model.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
            selected = {**selection, "onnx_sha256": digest(path), "card_sha256": digest(destination / "model.json"),
                        "runtime": [], "flat_controls": [], "probes": []}
            report["selections"].append(selected)
            choices, cpu_scores = choices_and_scores(model, manifest, data, "cpu")
            model.cuda()
            cuda_choices, cuda_scores = choices_and_scores(model, manifest, data)
            cpu = TransportFocusCandidate(destination, "cpu")
            gpu = TransportFocusCandidate(destination, "dml", profile_prefix=OUTPUT / selection["name"])
            assert gpu.device == "dml"
            runtimes = {"torch-cuda-fp32": (cuda_choices, cuda_scores)}
            for name, engine in (("onnx-cpu", cpu), ("onnx-dml", gpu)):
                picked, scores = {}, {}
                for index in choices:
                    group = manifest["groups"][index]
                    values = engine.predict(data[group["start"]:group["start"] + group["count"]])
                    picked[index], scores[index] = int(values.argmax()), values.tolist()
                runtimes[name] = (picked, scores)
            assert gpu.fallback is None and gpu.device == "dml"
            reference = next(row for variant in trained["variants"] if variant["name"] == selection["variant"] for row in variant["history"] if row["step"] == selection["step"])["validation"]
            for name in plan["runtimes"]:
                picked, scores = runtimes[name]
                measured = measure_dense(picked, manifest, data, labels, feasible, validation, baseline, plan["gates"])
                if name == "torch-cuda-fp32":
                    assert measured == reference
                delta = max(float(np.abs(np.asarray(scores[i]) - np.asarray(cpu_scores[i])).max()) for i in choices)
                runtime = {"name": name, **measured, "torch_cpu_score_max_abs": delta,
                           "changed_component_choices_from_torch_cpu": sum(picked[i] != choices[i] for i in choices), "group_scores": scores}
                selected["runtime"].append(runtime)
                (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
                assert delta < plan["runtime_score_max_abs"]
                for row, (case, source, holes) in zip(runtime["rows"], validation):
                    result = reconstruct(source, case["group_indices"], picked, manifest["groups"], data)
                    assert np.array_equal(result[~holes], source[~holes])
                    error = np.abs(result.astype(np.int16) - source)[holes]
                    row["local_error"] = {"maximum_channel_error_rgb8": int(error.max()),
                                          "p95_channel_error_rgb8": float(np.quantile(error, .95))}
                    path = OUTPUT / selection["name"] / name / row["id"] / f'{row["radius"]}.png'
                    path.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(result).save(path)
                    row["result_sha256"] = digest(path)
                print(json.dumps({"selection": selection["name"], "runtime": name, "mae_rgb8": measured["mean_missing_mae_rgb8"],
                                  "passed": measured["all_radius_gates_passed"], "score_delta": delta}), flush=True)
            for index in (min(choices), max(choices)):
                group = manifest["groups"][index]
                inputs = np.array(data[group["start"]:group["start"] + group["count"]], copy=True)
                a, b = cpu.predict(inputs), gpu.predict(inputs)
                probe = {"group_index": index, "candidates": len(inputs), "cpu_dml_max_abs": float(np.abs(a - b).max()),
                         "gpu_repeat_max_abs": float(np.abs(gpu.predict(inputs) - b).max())}
                assert probe["cpu_dml_max_abs"] < plan["runtime_score_max_abs"] and probe["gpu_repeat_max_abs"] == 0
                selected["probes"].append(probe)
            for identifier, colour, radius, source, holes in flat_cases(composition["flat_controls"]):
                groups = corrected_groups(source, holes, np.ones(holes.shape, bool))
                picked = [int(gpu.predict(group.inputs).argmax()) for group in groups]
                assert np.array_equal(compose(source, groups, picked), source)
                selected["flat_controls"].append({"id": identifier, "colour": colour, "radius": radius, "max_rgb8_difference": 0})
            assert gpu.fallback is None
            def controlled_failure(feeds):
                raise RuntimeError("Controlled GPU failure for fresh CPU recovery")
            gpu._run = controlled_failure
            assert np.array_equal(gpu.predict(inputs), a) and gpu.device == "cpu"
            cpu.close()
            gpu.close()
            profiles, providers = [], Counter()
            for filename in gpu.profile_paths:
                path = Path(filename)
                profiles.append({"path": path.name, "sha256": digest(path)})
                for event in json.loads(path.read_text(encoding="utf-8")):
                    provider = event.get("args", {}).get("provider")
                    if provider:
                        providers[provider] += 1
            assert providers["DmlExecutionProvider"] > 0
            selected.update(fresh_cpu_recovery_exact=True, profiles=profiles, provider_kernel_events=dict(providers))
            (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            model = None
            torch.cuda.empty_cache()
        report["completed"] = True
        (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        summary = json.loads(json.dumps(report))
        for selected in summary["selections"]:
            for runtime in selected["runtime"]:
                runtime.pop("group_scores")
        with SUMMARY.open("x", encoding="utf-8") as stream:
            json.dump({**summary, "report_sha256": digest(OUTPUT / "report.json"), "training": trained}, stream, indent=2)
        print(json.dumps({"completed": True, "summary_sha256": digest(SUMMARY)}))
    except Exception as error:
        report["failure"] = {"type": type(error).__name__, "message": str(error)}
        (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    prepare() if parser.parse_args().action == "prepare" else run()
