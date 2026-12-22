"""Frozen donor-ranker orientation sensitivity and a prespecified eight-score mean."""
import argparse
import json
import os
import time

import numpy as np
from PIL import Image
import torch

from beautystudio.model_store import ROOT, digest
from scripts.diagnose_repair_transport import OUTPUT as DIAGNOSTIC
from scripts.evaluate_repair_texture import flat_cases
from training.context_transport_ranker import from_state
from training.dense_transport import candidates
from training.donor_symmetry import ORIENTATIONS, mean_logits, orbit_scores, transform
from training.repair_transport import compose
from training.train_risk_ranker import checked as training_checked, PLAN as TRAIN_PLAN, OUTPUT as TRAINING, CONTROL, PARENT, load_cache, measure_dense
from training.train_transport_ranker import reconstruct

PLAN = ROOT / "data/examples/native-donor-symmetry-plan-v1.json"
OUTPUT = ROOT / ".artifacts/native-donor-symmetry-v1"
SUMMARY = ROOT / "docs/results/donor-symmetry-v1.json"


def prepare():
    prior, manifest = training_checked(verify_cache=False)
    trained = json.loads((TRAINING / "report.json").read_text(encoding="utf-8"))
    assert trained["completed"]
    models = []
    for name, path, reference in (("parent-13000", PARENT, "initial"),
                                   ("soft-full-14000", CONTROL / "full/checkpoint-001000.pt", "control-final"),
                                   ("risk-14000", TRAINING / "risk/checkpoint-001000.pt", "risk-final")):
        models.append({"name": name, "checkpoint": str(path.relative_to(ROOT)).replace("\\", "/"),
                       "sha256": digest(path), "reference": reference})
    probes = []
    for radius in (3, 6, 12):
        indices = [i for i, g in enumerate(manifest["groups"]) if g["split"] == "val" and g["radius"] == radius]
        probes.extend([indices[0], indices[-1]])
    plan = {"protocol": "native-donor-symmetry-v1", "training_plan_sha256": digest(TRAIN_PLAN),
            "training_report_sha256": digest(TRAINING / "report.json"), "models": models,
            "orientations": ORIENTATIONS, "aggregate": "Arithmetic mean of all eight logits in float64; one original candidate selected by argmax. No RGB blending or interpolation. No orientation/model selected from diagnostic outcomes.",
            "quality": "Unchanged 192 cases and all original radius/boundary/texture gates. Identity choices and metrics must reproduce frozen checkpoints.",
            "gates": prior["gates"], "inference_chunk": 384, "precision": "FP32; deterministic; TF32 disabled",
            "probes": probes, "probe_reorientation": 5, "runtime_score_max_abs": .001,
            "probe_acceptance": "CPU/CUDA and reoriented orbit means agree within .001; selected index must match or produce exactly the same masked RGB.",
            "flat_controls": "All 18 frozen colours/radii, actual CUDA eight-orientation scoring and exact composition for each model.",
            "visual_rule": "First small case, known bright insertion, and three worst mean-result MAE regressions against LaMa per model. Compare identity and orbit mean on the same weights.",
            "code_sha256": {name: digest(ROOT / name) for name in ("training/donor_symmetry.py", "scripts/diagnose_donor_symmetry.py")},
            "limitations": ["Same repeatedly used development cohort; not independent final quality validation.", "Pixel reconstruction with synthetic masks, not professional beauty after images.", "Orientation sensitivity is not by itself proof of a specific encoder failure.", "Eight evaluations per input; measured latency is not a Photoshop end-to-end benchmark."],
            "production_enabled": False, "professional_quality_verified": False, "reserved_test_images_opened": False}
    with PLAN.open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN), "models": [row["name"] for row in models]}), flush=True)


def checked():
    _, manifest = training_checked(verify_cache=False)
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    assert digest(TRAIN_PLAN) == plan["training_plan_sha256"] and digest(TRAINING / "report.json") == plan["training_report_sha256"]
    for name, checksum in plan["code_sha256"].items():
        assert digest(ROOT / name) == checksum
    for model in plan["models"]:
        assert digest(ROOT / model["checkpoint"]) == model["sha256"]
    return plan, manifest


def same_rgb(inputs, a, b):
    support = inputs[0, 6] > 0
    return np.array_equal(inputs[a, 3:6][:, support], inputs[b, 3:6][:, support])


def run():
    plan, manifest = checked()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    data, costs, feasible, validation = load_cache(manifest)
    trained = json.loads((TRAINING / "report.json").read_text(encoding="utf-8"))
    references = {"initial": trained["variants"][0]["history"][0]["validation"],
                  "control-final": trained["reused_control_history"][-1]["validation"],
                  "risk-final": trained["variants"][0]["history"][-1]["validation"]}
    baseline = json.loads((DIAGNOSTIC / "report.json").read_text(encoding="utf-8"))["baseline_radii"]
    flat = json.loads((ROOT / "data/examples/native-transport-composition-plan-v1.json").read_text(encoding="utf-8"))["flat_controls"]
    indices = [i for i, g in enumerate(manifest["groups"]) if g["split"] == "val"]
    first = manifest["groups"][indices[0]]["start"]
    last = manifest["groups"][indices[-1]]["start"] + manifest["groups"][indices[-1]]["count"]
    OUTPUT.mkdir(exist_ok=False)
    report = {"completed": False, "plan_sha256": digest(PLAN), "validation_candidates": last - first,
              "validation_groups": len(indices), "models": [], "production_enabled": False,
              "professional_quality_verified": False, "reserved_test_images_opened": False}
    try:
        for selected in plan["models"]:
            started = time.monotonic()
            state = torch.load(ROOT / selected["checkpoint"], map_location="cpu", weights_only=True)
            model = from_state(state).cuda().eval()
            cpu_model = from_state(state).eval()
            def predict_cuda(inputs):
                return model(torch.from_numpy(inputs).to(device="cuda", dtype=torch.float32) / 255).cpu().numpy()
            def predict_cpu(inputs):
                return cpu_model(torch.from_numpy(inputs).float() / 255).numpy()
            matrix = np.empty((last - first, 8), np.float32)
            with torch.inference_mode():
                score_started = time.monotonic()
                for a in range(first, last, plan["inference_chunk"]):
                    b = min(a + plan["inference_chunk"], last)
                    matrix[a - first:b - first] = orbit_scores(predict_cuda, data[a:b])
                score_seconds = time.monotonic() - score_started
            matrix_path = OUTPUT / (selected["name"] + "-scores.npy")
            with matrix_path.open("xb") as stream:
                np.save(stream, matrix, allow_pickle=False)
            print(json.dumps({"model": selected["name"], "candidate_orientations_scored": matrix.size, "seconds": score_seconds}), flush=True)
            identity, averaged, group_rows = {}, {}, []
            for index in indices:
                group = manifest["groups"][index]
                a, b = group["start"], group["start"] + group["count"]
                values = matrix[a - first:b - first]
                choices = values.argmax(0)
                mean_choice = int(mean_logits(values).argmax())
                identity[index], averaged[index] = int(choices[0]), mean_choice
                all_choices = np.r_[choices, mean_choice]
                patches = data[a + all_choices][:, 3:6]
                support = data[a][6] > 0
                pixels = patches[:, :, support]
                identical_rgb = np.all(pixels == pixels[:1], axis=(1, 2))
                centered = values.astype(np.float64) - values.mean(0, dtype=np.float64)
                spread = float(np.sqrt(np.mean((centered - centered.mean(1, keepdims=True)) ** 2)))
                reference_costs = costs[a:b].astype(np.float64)
                group_rows.append({"index": index, "id": group["id"], "radius": group["radius"],
                                   "orientation_choices": choices.tolist(), "mean_choice": mean_choice,
                                   "orientation_same_rgb_as_identity": identical_rgb[:8].tolist(), "mean_same_rgb_as_identity": bool(identical_rgb[8]),
                                   "centered_score_rms": spread, "orientation_cost_regret_rgb8": (reference_costs[choices] - reference_costs.min()).tolist(),
                                   "orientation_texture_feasible": feasible[a + choices].tolist()})
            identity_measured = measure_dense(identity, manifest, data, costs, feasible, validation, baseline, plan["gates"])
            assert identity_measured == references[selected["reference"]]
            measured = measure_dense(averaged, manifest, data, costs, feasible, validation, baseline, plan["gates"])
            orientation_summary = [{"orientation": i, "flip": ORIENTATIONS[i][0], "quarter_turns": ORIENTATIONS[i][1],
                                    "different_choice_fraction": float(np.mean([row["orientation_choices"][i] != row["orientation_choices"][0] for row in group_rows])),
                                    "different_rgb_fraction": float(np.mean([not row["orientation_same_rgb_as_identity"][i] for row in group_rows])),
                                    "mean_cost_regret_rgb8": float(np.mean([row["orientation_cost_regret_rgb8"][i] for row in group_rows])),
                                    "texture_feasible_fraction": float(np.mean([row["orientation_texture_feasible"][i] for row in group_rows]))} for i in range(8)]
            result = {**selected, "scores_sha256": digest(matrix_path), "score_seconds": score_seconds,
                      "identity_validation": identity_measured, "mean_validation": measured, "orientation_summary": orientation_summary,
                      "group_diagnostics": group_rows, "mean_different_choice_fraction": float(np.mean([identity[i] != averaged[i] for i in indices])),
                      "mean_different_rgb_fraction": float(np.mean([not row["mean_same_rgb_as_identity"] for row in group_rows])),
                      "probes": [], "flat_controls": []}
            for row, (case, source, holes) in zip(measured["rows"], validation):
                restored = reconstruct(source, case["group_indices"], averaged, manifest["groups"], data)
                assert np.array_equal(restored[~holes], source[~holes])
                path = OUTPUT / selected["name"] / row["id"] / f'{row["radius"]}.png'
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(restored).save(path)
                row["result_sha256"] = digest(path)
            with torch.inference_mode():
                for index in plan["probes"]:
                    group = manifest["groups"][index]
                    a, b = group["start"], group["start"] + group["count"]
                    inputs = data[a:b]
                    expected = mean_logits(matrix[a - first:b - first])
                    cpu_values = orbit_scores(predict_cpu, inputs)
                    turned_values = orbit_scores(predict_cuda, transform(inputs, plan["probe_reorientation"]))
                    cpu_mean, turned_mean = mean_logits(cpu_values), mean_logits(turned_values)
                    cpu_error = float(np.max(np.abs(cpu_mean - expected)))
                    turned_error = float(np.max(np.abs(turned_mean - expected)))
                    original_choice, cpu_choice, turned_choice = int(expected.argmax()), int(cpu_mean.argmax()), int(turned_mean.argmax())
                    assert max(cpu_error, turned_error) < plan["runtime_score_max_abs"]
                    assert same_rgb(inputs, original_choice, cpu_choice) and same_rgb(inputs, original_choice, turned_choice)
                    result["probes"].append({"group_index": index, "cpu_mean_max_abs": cpu_error, "reoriented_mean_max_abs": turned_error,
                                             "original_choice": original_choice, "cpu_choice": cpu_choice, "reoriented_choice": turned_choice, "masked_rgb_exact": True})
                for identifier, colour, radius, source, holes in flat_cases(flat):
                    groups = candidates(source, holes, np.ones(holes.shape, bool))
                    picked = [int(mean_logits(orbit_scores(predict_cuda, group.inputs)).argmax()) for group in groups]
                    assert np.array_equal(compose(source, groups, picked), source)
                    result["flat_controls"].append({"id": identifier, "colour": colour, "radius": radius, "max_rgb8_difference": 0})
            result["elapsed_seconds"] = time.monotonic() - started
            report["models"].append(result)
            (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps({"model": selected["name"], "identity_mae": identity_measured["mean_missing_mae_rgb8"], "mean_mae": measured["mean_missing_mae_rgb8"],
                              "passed": measured["all_radius_gates_passed"], "changed_rgb_fraction": result["mean_different_rgb_fraction"]}), flush=True)
            model = cpu_model = state = None
            torch.cuda.empty_cache()
        report["completed"] = True
        (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        with SUMMARY.open("x", encoding="utf-8") as stream:
            json.dump({**report, "report_sha256": digest(OUTPUT / "report.json")}, stream, indent=2)
        print(json.dumps({"completed": True, "summary_sha256": digest(SUMMARY)}), flush=True)
    except Exception as error:
        report["failure"] = {"type": type(error).__name__, "message": str(error)}
        (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    prepare() if parser.parse_args().action == "prepare" else run()
