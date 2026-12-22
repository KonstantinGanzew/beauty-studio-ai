"""Diagnose score differences without changing the failed export/evaluation protocol."""
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np
import torch

from beautystudio.model_store import ROOT, digest
from scripts.evaluate_transport_ranker import PLAN as FAILED_PLAN, checked
from training.train_transport_ranker import OUTPUT as TRAINING, load_cache, choices_and_scores
from training.transport_ranker import DonorRanker
from training.transport_candidate import TransportCandidate


def run():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    plan, _, manifest = checked()
    directory = ROOT / ".artifacts/transport-precision-v1"
    directory.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    state = torch.load(TRAINING / plan["checkpoint"], map_location="cpu", weights_only=True)
    model = DonorRanker().eval()
    model.load_state_dict(state["model"], strict=True)
    data, _, _ = load_cache(manifest)
    all_scores, choices = {}, {}
    for name, device, tf32 in (("torch-cpu", "cpu", False), ("torch-cuda-tf32", "cuda", True), ("torch-cuda-fp32", "cuda", False)):
        torch.backends.cudnn.allow_tf32 = tf32
        model.to(device)
        picked, scores = choices_and_scores(model, manifest, data, device)
        all_scores[name], choices[name] = scores, picked
        print(json.dumps({"evaluated": name, "groups": len(scores)}), flush=True)
    engines = {"onnx-cpu": TransportCandidate(TRAINING / "onnx", "cpu"),
               "onnx-dml": TransportCandidate(TRAINING / "onnx", "dml", profile_prefix=directory / "onnx")}
    for name, engine in engines.items():
        scores, picked = {}, {}
        for index in choices["torch-cpu"]:
            group = manifest["groups"][index]
            values = engine.predict(data[group["start"]:group["start"] + group["count"]])
            scores[index], picked[index] = values.tolist(), int(values.argmax())
        all_scores[name], choices[name] = scores, picked
        assert engine.fallback is None
        engine.close()
        print(json.dumps({"evaluated": name, "groups": len(scores)}), flush=True)
    comparisons = []
    for name in all_scores:
        deltas = [float(np.abs(np.asarray(all_scores[name][index]) - np.asarray(all_scores["torch-cpu"][index])).max()) for index in choices[name]]
        comparisons.append({"name": name, "torch_cpu_score_max_abs": max(deltas),
                            "changed_component_choices_from_torch_cpu": sum(choices[name][index] != choices["torch-cpu"][index] for index in choices[name])})
    direct_delta = max(float(np.abs(np.asarray(all_scores["onnx-cpu"][i]) - np.asarray(all_scores["onnx-dml"][i])).max()) for i in choices["torch-cpu"])
    profiles, providers = [], Counter()
    for filename in engines["onnx-dml"].profile_paths:
        path = Path(filename)
        profiles.append({"path": path.name, "sha256": digest(path)})
        for event in json.loads(path.read_text(encoding="utf-8")):
            provider = event.get("args", {}).get("provider")
            if provider:
                providers[provider] += 1
    result = {"completed": True, "failed_evaluation_plan_sha256": digest(FAILED_PLAN), "checkpoint_sha256": plan["checkpoint_sha256"],
              "failure": "Initial evaluation assertion: original CUDA TF32 scores versus ONNX exceeded 0.001; no complete report was produced by v1.",
              "groups": len(choices["torch-cpu"]), "comparisons": comparisons, "cpu_dml_score_max_abs": direct_delta,
              "profiles": profiles, "provider_kernel_events": dict(providers), "scores": all_scores,
              "code_sha256": digest(ROOT / "scripts/check_transport_precision.py"), "production_enabled": False}
    (directory / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "scores"}))


if __name__ == "__main__":
    run()
