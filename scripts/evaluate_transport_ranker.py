"""Export and evaluate the selected learned donor ranker on actual CPU/DirectML inputs."""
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
from scripts.diagnose_repair_transport import OUTPUT as DIRECT
from scripts.diagnose_transport_composition import checked as composition_plan, corrected_groups
from scripts.evaluate_repair_texture import flat_cases
from training.repair_transport import compose
from training.train_transport_ranker import (PLAN as TRAIN_PLAN, OUTPUT as TRAINING, checked as training_checked,
                                             load_cache, choices_and_scores, measure, reconstruct)
from training.transport_ranker import ARCHITECTURE, DonorRanker
from training.transport_candidate import TransportCandidate

PLAN = ROOT / "data/examples/native-transport-ranking-evaluation-plan-v1.json"
OUTPUT = ROOT / ".artifacts/native-transport-ranking-evaluation-v1"
SUMMARY = ROOT / "docs/results/transport-ranking-v1.json"


def prepare():
    training_plan, _ = training_checked()
    training = json.loads((TRAINING / "report.json").read_text(encoding="utf-8"))
    assert training["completed"]
    plan = {"protocol": "native-transport-ranking-evaluation-v1", "training_plan_sha256": digest(TRAIN_PLAN),
            "training_report_sha256": digest(TRAINING / "report.json"), "checkpoint": training["best_checkpoint"],
            "checkpoint_sha256": training["best_checkpoint_sha256"], "selected_step": training["best_step"],
            "evaluations": ["torch-cuda", "onnx-cpu", "onnx-dml"], "gates": training_plan["gates"],
            "runtime_score_max_abs": .001, "selection": training_plan["selection"],
            "code_sha256": {name: digest(ROOT / name) for name in ("scripts/evaluate_transport_ranker.py", "training/transport_candidate.py")},
            "production_enabled": False, "professional_quality_verified": False}
    with PLAN.open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN), "selected_step": plan["selected_step"]}))


def checked():
    training_plan, manifest = training_checked()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    assert digest(TRAIN_PLAN) == plan["training_plan_sha256"] and digest(TRAINING / "report.json") == plan["training_report_sha256"]
    assert digest(TRAINING / plan["checkpoint"]) == plan["checkpoint_sha256"]
    for path, checksum in plan["code_sha256"].items():
        assert digest(ROOT / path) == checksum
    return plan, training_plan, manifest


def run():
    plan, training_plan, manifest = checked()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    training = json.loads((TRAINING / "report.json").read_text(encoding="utf-8"))
    torch.backends.cudnn.allow_tf32 = training["cudnn_allow_tf32"]
    for checkpoint in training["history"]:
        assert digest(TRAINING / checkpoint["checkpoint"]) == checkpoint["checkpoint_sha256"]
    state = torch.load(TRAINING / plan["checkpoint"], map_location="cpu", weights_only=True)
    model = DonorRanker().eval()
    model.load_state_dict(state["model"], strict=True)
    destination = TRAINING / "onnx"
    destination.mkdir(exist_ok=False)
    path = destination / "model.onnx"
    torch.onnx.export(model, torch.zeros(3, 9, 48, 48), str(path), input_names=["candidates"], output_names=["scores"],
                      opset_version=17, dynamic_axes={"candidates": {0: "candidates_count"}, "scores": {0: "candidates_count"}}, dynamo=False)
    graph = onnx.load(path)
    onnx.checker.check_model(graph)
    assert not graph.functions and not any(weight.external_data for weight in graph.graph.initializer)
    assert all(node.domain in ("", "ai.onnx") for node in graph.graph.node)
    card = {"architecture": ARCHITECTURE, "onnx_sha256": digest(path), "checkpoint_sha256": plan["checkpoint_sha256"],
            "training_plan_sha256": digest(TRAIN_PLAN), "evaluation_plan_sha256": digest(PLAN), "selected_step": plan["selected_step"],
            "parameter_count": training_plan["parameter_count"], "input": "Float32 N,9,48,48 visible/candidate native RGB and binary component/known masks, 0..1.",
            "output": "Float32 N donor-ranking logits. This model does not generate RGB; the composition is classical Dirichlet editing.",
            "dataset": manifest["dataset"], "code_license": "MIT", "production_enabled": False,
            "professional_quality_verified": False, "weights_in_source_archive": False,
            "adapter_sha256": digest(ROOT / "training/transport_candidate.py")}
    (destination / "model.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    OUTPUT.mkdir(exist_ok=False)
    data, labels, validation = load_cache(manifest)
    model.cuda()
    choices, torch_scores = choices_and_scores(model, manifest, data)
    report = {"plan_sha256": digest(PLAN), "completed": False, "selected_step": plan["selected_step"],
              "onnx_sha256": digest(path), "card_sha256": digest(destination / "model.json"), "runtime": [], "probes": [],
              "flat_controls": [], "production_enabled": False, "professional_quality_verified": False,
              "reserved_test_images_opened": False}
    baseline = json.loads((DIRECT / "report.json").read_text(encoding="utf-8"))["baseline_radii"]
    cpu = TransportCandidate(destination, "cpu")
    gpu = TransportCandidate(destination, "dml", profile_prefix=OUTPUT / "onnx")
    assert gpu.device == "dml"
    all_choices, all_scores = {"torch-cuda": choices}, {"torch-cuda": torch_scores}
    for name, engine in (("onnx-cpu", cpu), ("onnx-dml", gpu)):
        picked, scores = {}, {}
        for index in choices:
            group = manifest["groups"][index]
            inputs = data[group["start"]:group["start"] + group["count"]]
            values = engine.predict(inputs)
            picked[index], scores[index] = int(values.argmax()), values.tolist()
        all_choices[name], all_scores[name] = picked, scores
    assert gpu.fallback is None and gpu.device == "dml"
    selected_validation = next(row for row in training["history"] if row["step"] == plan["selected_step"])["validation"]
    for name in plan["evaluations"]:
        scores = measure(all_choices[name], manifest, data, labels, validation, baseline, plan["gates"])
        if name == "torch-cuda":
            assert scores == selected_validation
        for row, (case, source, holes) in zip(scores["rows"], validation):
            result = reconstruct(source, case["group_indices"], all_choices[name], manifest["groups"], data)
            assert np.array_equal(result[~holes], source[~holes])
            path = OUTPUT / name / row["id"] / f'{row["radius"]}.png'
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(result).save(path)
            row["result_sha256"] = digest(path)
        delta = max(float(np.max(np.abs(np.asarray(torch_scores[index]) - np.asarray(all_scores[name][index])))) for index in choices)
        assert delta < plan["runtime_score_max_abs"]
        report["runtime"].append({"name": name, **scores, "torch_cuda_score_max_abs": delta,
                                   "changed_component_choices_from_cuda": sum(all_choices[name][index] != choices[index] for index in choices),
                                   "group_scores": all_scores[name]})
        print(json.dumps({"runtime": name, "radii": scores["radii"], "score_delta": delta}), flush=True)
    model.cpu()
    for index in (min(choices), max(choices)):
        group = manifest["groups"][index]
        inputs = np.array(data[group["start"]:group["start"] + group["count"]], copy=True)
        with torch.inference_mode():
            reference = model(torch.from_numpy(inputs).float() / 255).numpy()
        a, b = cpu.predict(inputs), gpu.predict(inputs)
        repeat = gpu.predict(inputs)
        probe = {"group_index": index, "candidates": len(inputs), "torch_cpu_onnx_max_abs": float(np.abs(reference - a).max()),
                 "cpu_dml_max_abs": float(np.abs(a - b).max()), "gpu_repeat_max_abs": float(np.abs(repeat - b).max())}
        assert max(probe[key] for key in ("torch_cpu_onnx_max_abs", "cpu_dml_max_abs")) < plan["runtime_score_max_abs"]
        assert probe["gpu_repeat_max_abs"] == 0
        report["probes"].append(probe)
    composition, _ = composition_plan()
    for identifier, colour, radius, source, holes in flat_cases(composition["flat_controls"]):
        groups = corrected_groups(source, holes, np.ones(holes.shape, bool))
        selected = [int(gpu.predict(group.inputs).argmax()) for group in groups]
        result = compose(source, groups, selected)
        assert np.array_equal(result, source)
        report["flat_controls"].append({"id": identifier, "colour": colour, "radius": radius, "max_rgb8_difference": 0})
    def controlled_failure(feeds):
        raise RuntimeError("Controlled GPU failure for fresh CPU recovery")
    gpu._run = controlled_failure
    assert np.array_equal(gpu.predict(inputs), a) and gpu.device == "cpu"
    cpu.close()
    gpu.close()
    providers, profiles = Counter(), []
    for filename in gpu.profile_paths:
        path = Path(filename)
        profiles.append({"path": path.name, "sha256": digest(path)})
        for event in json.loads(path.read_text(encoding="utf-8")):
            provider = event.get("args", {}).get("provider")
            if provider:
                providers[provider] += 1
    assert providers["DmlExecutionProvider"] > 0
    report.update(completed=True, fresh_cpu_recovery_exact=True, provider_kernel_events=dict(providers), profiles=profiles)
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with SUMMARY.open("x", encoding="utf-8") as stream:
        json.dump({**report, "report_sha256": digest(OUTPUT / "report.json"), "training": training,
                   "data_summary": {key: manifest[key] for key in ("train_groups", "train_subjects", "validation_subjects", "inputs_shape", "rejected_training_groups")}}, stream, indent=2)
    print(json.dumps({"completed": True, "summary_sha256": digest(SUMMARY), "providers": dict(providers)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    prepare() if parser.parse_args().action == "prepare" else run()
