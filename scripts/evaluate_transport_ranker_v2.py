"""Evaluate frozen full-precision scores; retain the earlier rejected TF32 comparison."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import onnx
from PIL import Image
import torch

from beautystudio.model_store import ROOT, digest
from scripts.diagnose_repair_transport import OUTPUT as DIRECT
from scripts.diagnose_transport_composition import checked as composition_plan, corrected_groups
from scripts.evaluate_repair_texture import flat_cases
from scripts.evaluate_transport_ranker import checked as original_checked
from training.repair_transport import compose
from training.train_transport_ranker import (OUTPUT as TRAINING, PLAN as TRAIN_PLAN, checked as training_checked,
                                             load_cache, measure, reconstruct)
from training.transport_ranker import ARCHITECTURE, DonorRanker
from training.transport_candidate import TransportCandidate

PLAN = ROOT / "data/examples/native-transport-ranking-evaluation-plan-v2.json"
OUTPUT = ROOT / ".artifacts/native-transport-ranking-evaluation-v2"
SUMMARY = ROOT / "docs/results/transport-ranking-v1.json"
PRECISION = ROOT / ".artifacts/transport-precision-v1/report.json"


def export(directory=None):
    training_plan, manifest = training_checked()
    training = json.loads((TRAINING / "report.json").read_text(encoding="utf-8"))
    assert training["completed"]
    checkpoint = TRAINING / training["best_checkpoint"]
    assert digest(checkpoint) == training["best_checkpoint_sha256"]
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = DonorRanker().eval()
    model.load_state_dict(state["model"], strict=True)
    torch.set_num_threads(2)
    destination = Path(directory).resolve() if directory else TRAINING / "onnx"
    destination.mkdir(exist_ok=False)
    path = destination / "model.onnx"
    torch.onnx.export(model, torch.zeros(3, 9, 48, 48), str(path), input_names=["candidates"], output_names=["scores"],
                      opset_version=17, dynamic_axes={"candidates": {0: "candidates_count"}, "scores": {0: "candidates_count"}}, dynamo=False)
    graph = onnx.load(path)
    onnx.checker.check_model(graph)
    assert not graph.functions and not any(weight.external_data for weight in graph.graph.initializer)
    assert all(node.domain in ("", "ai.onnx") for node in graph.graph.node)
    card = {"architecture": ARCHITECTURE, "onnx_sha256": digest(path), "checkpoint_sha256": digest(checkpoint),
            "training_plan_sha256": digest(TRAIN_PLAN), "selected_step": training["best_step"],
            "parameter_count": training_plan["parameter_count"], "dataset": manifest["dataset"],
            "output": "Scores for observed donor candidates; composition is classical Dirichlet editing.",
            "code_license": "MIT", "production_enabled": False, "professional_quality_verified": False,
            "weights_in_source_archive": False, "adapter_sha256": digest(ROOT / "training/transport_candidate.py"),
            "exporter_sha256": digest(ROOT / "scripts/evaluate_transport_ranker_v2.py")}
    (destination / "model.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    print(json.dumps({"onnx_sha256": digest(path), "directory": str(destination)}))


def prepare():
    prior, training_plan, _ = original_checked()
    precision = json.loads(PRECISION.read_text(encoding="utf-8"))
    assert precision["completed"] and precision["groups"] == 576
    result = {"protocol": "native-transport-ranking-evaluation-v2", "precision_report_sha256": digest(PRECISION),
              "selected_step": prior["selected_step"], "checkpoint_sha256": prior["checkpoint_sha256"],
              "onnx_sha256": digest(TRAINING / "onnx/model.onnx"), "card_sha256": digest(TRAINING / "onnx/model.json"),
              "gates": training_plan["gates"], "runtime_score_max_abs": .001,
              "score_reference": "Torch CPU. CUDA FP32 disables cuDNN TF32; original training used TF32 and remains documented separately.",
              "evaluations": {"torch-cuda": "torch-cuda-fp32", "onnx-cpu": "onnx-cpu", "onnx-dml": "onnx-dml"},
              "code_sha256": {name: digest(ROOT / name) for name in ("scripts/evaluate_transport_ranker_v2.py", "scripts/check_transport_precision.py")},
              "production_enabled": False, "professional_quality_verified": False}
    with PLAN.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN)}))


def checked():
    _, training_plan, manifest = original_checked()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    assert digest(PRECISION) == plan["precision_report_sha256"]
    assert digest(TRAINING / "onnx/model.onnx") == plan["onnx_sha256"] and digest(TRAINING / "onnx/model.json") == plan["card_sha256"]
    for path, checksum in plan["code_sha256"].items():
        assert digest(ROOT / path) == checksum
    return plan, training_plan, manifest


def run():
    plan, _, manifest = checked()
    precision = json.loads(PRECISION.read_text(encoding="utf-8"))
    training = json.loads((TRAINING / "report.json").read_text(encoding="utf-8"))
    for record in training["history"]:
        assert digest(TRAINING / record["checkpoint"]) == record["checkpoint_sha256"]
    data, labels, validation = load_cache(manifest)
    baseline = json.loads((DIRECT / "report.json").read_text(encoding="utf-8"))["baseline_radii"]
    OUTPUT.mkdir(exist_ok=False)
    report = {"completed": False, "plan_sha256": digest(PLAN), "selected_step": plan["selected_step"],
              "onnx_sha256": plan["onnx_sha256"], "card_sha256": plan["card_sha256"], "runtime": [],
              "flat_controls": [], "production_enabled": False, "professional_quality_verified": False,
              "reserved_test_images_opened": False, "precision_summary": {key: value for key, value in precision.items() if key != "scores"}}
    for name, mode in plan["evaluations"].items():
        scores = {int(key): values for key, values in precision["scores"][mode].items()}
        choices = {index: int(np.argmax(values)) for index, values in scores.items()}
        measured = measure(choices, manifest, data, labels, validation, baseline, plan["gates"])
        delta = next(row["torch_cpu_score_max_abs"] for row in precision["comparisons"] if row["name"] == mode)
        assert delta < plan["runtime_score_max_abs"]
        for row, (case, source, holes) in zip(measured["rows"], validation):
            result = reconstruct(source, case["group_indices"], choices, manifest["groups"], data)
            assert np.array_equal(result[~holes], source[~holes])
            path = OUTPUT / name / row["id"] / f'{row["radius"]}.png'
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(result).save(path)
            row["result_sha256"] = digest(path)
        report["runtime"].append({"name": name, "precision_mode": mode, **measured, "torch_cpu_score_max_abs": delta,
                                   "changed_component_choices_from_torch_cpu": sum(choices[i] != int(np.argmax(precision["scores"]["torch-cpu"][str(i)])) for i in choices),
                                   "group_scores": scores})
        print(json.dumps({"runtime": name, "radii": measured["radii"], "score_delta": delta}), flush=True)
        (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    cpu = TransportCandidate(TRAINING / "onnx", "cpu")
    gpu = TransportCandidate(TRAINING / "onnx", "dml", profile_prefix=OUTPUT / "onnx")
    assert gpu.device == "dml"
    probes = []
    for index in (min(choices), max(choices)):
        group = manifest["groups"][index]
        inputs = np.array(data[group["start"]:group["start"] + group["count"]], copy=True)
        a, b = cpu.predict(inputs), gpu.predict(inputs)
        repeat = gpu.predict(inputs)
        row = {"group_index": index, "candidates": len(inputs), "cpu_dml_max_abs": float(np.abs(a - b).max()),
               "gpu_repeat_max_abs": float(np.abs(repeat - b).max())}
        assert row["cpu_dml_max_abs"] < plan["runtime_score_max_abs"] and row["gpu_repeat_max_abs"] == 0
        probes.append(row)
    composition, _ = composition_plan()
    for identifier, colour, radius, source, holes in flat_cases(composition["flat_controls"]):
        groups = corrected_groups(source, holes, np.ones(holes.shape, bool))
        picked = [int(gpu.predict(group.inputs).argmax()) for group in groups]
        assert np.array_equal(compose(source, groups, picked), source)
        report["flat_controls"].append({"id": identifier, "colour": colour, "radius": radius, "max_rgb8_difference": 0})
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
    report.update(completed=True, fresh_cpu_recovery_exact=True, probes=probes, provider_kernel_events=dict(providers), profiles=profiles)
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with SUMMARY.open("x", encoding="utf-8") as stream:
        json.dump({**report, "report_sha256": digest(OUTPUT / "report.json"), "training": training,
                   "data_summary": {key: manifest[key] for key in ("train_groups", "train_subjects", "validation_subjects", "inputs_shape", "rejected_training_groups")}}, stream, indent=2)
    with (ROOT / "docs/results/transport-precision-v1.json").open("x", encoding="utf-8") as stream:
        json.dump({key: value for key, value in precision.items() if key != "scores"} | {"report_sha256": digest(PRECISION)}, stream, indent=2)
    print(json.dumps({"completed": True, "summary_sha256": digest(SUMMARY)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "prepare", "run"))
    parser.add_argument("--directory")
    args = parser.parse_args()
    if args.action == "export":
        export(args.directory)
    elif args.action == "prepare":
        prepare()
    else:
        run()
