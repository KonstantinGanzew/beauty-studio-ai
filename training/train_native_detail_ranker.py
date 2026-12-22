"""Native-resolution residual features versus the existing matched full-candidate control."""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch

from beautystudio.model_store import ROOT, digest
from scripts.diagnose_repair_transport import OUTPUT as BASE_DIAGNOSTIC
from scripts.evaluate_repair_texture import equal_state
from training.native_detail_ranker import ARCHITECTURE as DETAIL_ARCHITECTURE, initialize
from training.focused_transport_ranker import ARCHITECTURE as PARENT_ARCHITECTURE
from training.dense_ranking import sample_candidates, texture_ranking_loss
from training.train import save_checkpoint
from training.train_full_ranker import checked as control_checked, PLAN as CONTROL_PLAN, OUTPUT as CONTROL
from training.train_full_ranker import PARENT, PREVIOUS_EVALUATION, load_cache, measure_dense
from training.transport_batching import choices_and_scores

PLAN = ROOT / "data/examples/native-detail-ranking-training-plan-v1.json"
OUTPUT = ROOT / "runs/native-detail-ranking-v1"
CONTROL_REVIEW = ROOT / "docs/results/full-ranking-v1.json"
SYMMETRY = ROOT / "docs/results/donor-symmetry-v1.json"
SYMMETRY_REVIEW = ROOT / "docs/results/donor-symmetry-review-v1.json"
PREFLIGHT = ROOT / ".artifacts/native-detail-preflight-v1.json"


def prepare():
    previous, _ = control_checked(verify_cache=False)
    trained = json.loads((CONTROL / "report.json").read_text(encoding="utf-8"))
    review = json.loads(CONTROL_REVIEW.read_text(encoding="utf-8"))
    assert json.loads(SYMMETRY.read_text(encoding="utf-8"))["completed"] and json.loads(SYMMETRY_REVIEW.read_text(encoding="utf-8"))["completed"]
    assert trained["completed"] and review["completed"] and trained["reference_subset_batches_exact"]
    assert trained["group_and_augmentation_rngs_exact"] and trained["reference_sampling_sequence_verified"]
    preflight = json.loads(PREFLIGHT.read_text(encoding="utf-8"))
    assert preflight["completed"] and preflight["native_model_sha256"] == digest(ROOT / "training/native_detail_ranker.py")
    result = {"protocol": "native-detail-ranking-training-v1", "control_plan_sha256": digest(CONTROL_PLAN),
              "control_report_sha256": digest(CONTROL / "report.json"), "control_review_sha256": digest(CONTROL_REVIEW),
              "symmetry_sha256": digest(SYMMETRY), "symmetry_review_sha256": digest(SYMMETRY_REVIEW),
              "preflight_sha256": digest(PREFLIGHT), "parameter_count": preflight["parameter_count"],
              "parent_checkpoint_sha256": digest(PARENT), "initial_steps": 13000, "additional_steps": 1000, "checkpoint_interval": 500,
              "variants": {"detail": True}, "batch_groups": 16, "sampled_candidates_max": 32,
              "sampling": previous["sampling"], "reference_sampling_sequence_sha256": previous["reference_sampling_sequence_sha256"],
              "architecture": DETAIL_ARCHITECTURE, "architecture_change": "Add a zero-output native-resolution branch: two stride-1 3x3 convolutions 9->8->8 with SiLU; native pooling over insertion, inner boundary, observed outer ring and all observed context; nonlinear 32->16->1 scoring. No RGB synthesis, resizing or blur.",
              "loss": "Same full-candidate soft-label cross entropy as the reused control, equal group weighting and target softmax(-cost / 1). Costs are labels only.",
              "hypothesis": "Local nonlinear features computed before any spatial decimation may improve detail and boundary discrimination. Orientation sensitivity motivates this representation test but does not prove its cause or imply this branch is rotation invariant.",
              "new_branch_seed": previous["new_branch_seed"], "optimizer": "Restore both parent AdamW groups; add a fresh third group for the native detail branch with matching lr .0003, weight decay .0001, betas and eps. Shared global clipping includes all parameters.", "temperature_rgb8": 1.,
              "gradient_clip": 1., "threads": 2, "inference_chunk": 384, "precision": previous["precision"],
              "selection": previous["selection"], "gates": previous["gates"],
              "control_reuse": "Full-candidate soft-label cross entropy from native-full-ranking-v1, steps 0/500/1000. Require identical initial scores, all sampled-reference and actual full-input batch bytes at 1/500/1000, group/augmentation sequence and final RNG states. Do not retrain the control.",
              "budget": "Exactly 1000 additional steps; no automatic extension from development results.",
              "code_sha256": {name: digest(ROOT / name) for name in ("training/native_detail_ranker.py", "training/train_native_detail_ranker.py")},
              "production_enabled": False, "professional_quality_verified": False,
              "limitations": ["Same repeatedly used development cohort; not an independent final quality test.", "Synthetic reconstruction costs, not professional beauty after images.", "Argmax quality and texture gates remain separate; reducing expected cost alone is not success.", "New branch changes capacity, compute and the global clipping norm; this is not a pure test of strided versus non-strided convolutions."]}
    with PLAN.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN), "steps": 1000}), flush=True)


def checked(verify_cache=True):
    _, manifest = control_checked(verify_cache=verify_cache)
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    for path, key in ((CONTROL_PLAN, "control_plan_sha256"), (CONTROL / "report.json", "control_report_sha256"),
                      (PARENT, "parent_checkpoint_sha256"), (CONTROL_REVIEW, "control_review_sha256"),
                      (SYMMETRY, "symmetry_sha256"), (SYMMETRY_REVIEW, "symmetry_review_sha256"), (PREFLIGHT, "preflight_sha256")):
        assert digest(path) == plan[key]
    for name, checksum in plan["code_sha256"].items():
        assert digest(ROOT / name) == checksum
    return plan, manifest


def run():
    # CompactDonors verifies its payload hashes when loading into RAM below.
    plan, manifest = checked(verify_cache=False)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(plan["threads"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    data, costs, feasible, validation = load_cache(manifest)
    base = json.loads((BASE_DIAGNOSTIC / "report.json").read_text(encoding="utf-8"))["baseline_radii"]
    previous = json.loads(PREVIOUS_EVALUATION.read_text(encoding="utf-8"))
    selected = next(row for row in previous["selections"] if row["variant"] == "cost" and row["step"] == 2000)
    parent_runtime = next(row for row in selected["runtime"] if row["name"] == "torch-cuda-fp32")
    reference = {(row["id"], row["radius"]): row for row in parent_runtime["rows"]}
    reference_scores = parent_runtime["group_scores"]
    train_indices = [i for i, g in enumerate(manifest["groups"]) if g["split"] == "train"]
    control_report = json.loads((CONTROL / "report.json").read_text(encoding="utf-8"))
    control = next(v for v in control_report["variants"] if v["name"] == "full")
    reference_batches = {row["step"]: row["reference_subset_sha256"] for row in control["recorded_batches"]}
    full_reference_batches = {row["step"]: row["sha256"] for row in control["recorded_batches"]}
    OUTPUT.mkdir(exist_ok=False)
    report = {"plan_sha256": digest(PLAN), "completed": False, "variants": [], "device": torch.cuda.get_device_name(),
              "cudnn_allow_tf32": False, "matmul_allow_tf32": False, "production_enabled": False,
              "professional_quality_verified": False, "reserved_test_images_opened": False}
    for name, detail in plan["variants"].items():
        state = torch.load(PARENT, map_location="cpu", weights_only=True)
        model, optimizer = initialize(state, detail, seed=plan["new_branch_seed"])
        architecture = DETAIL_ARCHITECTURE if detail else PARENT_ARCHITECTURE
        assert all(g["lr"] == .0003 and g["weight_decay"] == .0001 for g in optimizer.param_groups)
        rng = np.random.default_rng()
        rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        folder = OUTPUT / name
        folder.mkdir()
        variant = {"name": name, "architecture": architecture, "detail": detail, "completed": False,
                   "parameter_count": sum(p.numel() for p in model.parameters()), "history": [], "recorded_batches": []}
        report["variants"].append(variant)
        sequence = hashlib.sha256()
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        def checkpoint(step, loss=None):
            choices, scores = choices_and_scores(model, manifest, data, chunk=plan["inference_chunk"])
            measured = measure_dense(choices, manifest, data, costs, feasible, validation, base, plan["gates"])
            if step == 0:
                assert all(row["choices"] == reference[(row["id"], row["radius"])]["choices"] and row["metrics"] == reference[(row["id"], row["radius"])]["metrics"] for row in measured["rows"])
                max_error = max(float(np.max(np.abs(np.asarray(score) - reference_scores[str(i)]))) for i, score in scores.items())
                assert max_error < .001
                variant["initial_parent_cuda_score_max_abs"] = max_error
                variant["initial_scores_sha256"] = hashlib.sha256(np.concatenate([np.asarray(scores[i], dtype="<f4") for i in sorted(scores)]).tobytes()).hexdigest()
            path = folder / f"checkpoint-{step:06d}.pt"
            save_checkpoint(path, {"plan_sha256": digest(PLAN), "architecture": architecture, "variant": name,
                                   "step": step, "total_steps": step + plan["initial_steps"], "model": model.state_dict(),
                                   "optimizer": optimizer.state_dict(), "numpy_rng": rng.bit_generator.state,
                                   "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()})
            variant["history"].append({"step": step, "total_steps": step + plan["initial_steps"], "last_loss": loss,
                                       "validation": measured, "checkpoint": path.name, "checkpoint_sha256": digest(path),
                                       "elapsed_seconds": time.monotonic() - started})
            (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps({"variant": name, "additional_step": step, "mae_rgb8": measured["mean_missing_mae_rgb8"],
                              "texture_feasible_choice_fraction": measured["texture_feasible_choice_fraction"],
                              "passed": measured["all_radius_gates_passed"], "seconds": time.monotonic() - started}), flush=True)
            model.train()
        checkpoint(0)
        for step in range(1, plan["additional_steps"] + 1):
            batch, labels, allowed, lengths = [], [], [], []
            reference_inputs, reference_labels, reference_allowed = [], [], []
            for _ in range(plan["batch_groups"]):
                index = train_indices[int(rng.integers(len(train_indices)))]
                group = manifest["groups"][index]
                a, b = group["start"], group["start"] + group["count"]
                picked = sample_candidates(costs[a:b], feasible[a:b], rng, plan["sampled_candidates_max"])
                inputs = data[a:b]
                flip, turns = bool(rng.integers(2)), int(rng.integers(4))
                sequence.update(np.asarray([index, flip, turns, len(picked), *picked], dtype="<i8").tobytes())
                if flip:
                    inputs = inputs[:, :, :, ::-1]
                augmented = np.rot90(inputs, turns, axes=(2, 3))
                batch.append(augmented)
                labels.append(costs[a:b])
                allowed.append(feasible[a:b])
                lengths.append(b - a)
                if step == 1 or step % plan["checkpoint_interval"] == 0:
                    reference_inputs.append(augmented[picked])
                    reference_labels.append(costs[a + picked])
                    reference_allowed.append(feasible[a + picked])
            inputs = np.concatenate(batch)
            targets, eligible = np.concatenate(labels), np.concatenate(allowed)
            if step == 1 or step % plan["checkpoint_interval"] == 0:
                reference_hash = hashlib.sha256(np.concatenate(reference_inputs).tobytes() + np.concatenate(reference_labels).tobytes() + np.concatenate(reference_allowed).tobytes()).hexdigest()
                assert reference_hash == reference_batches[step]
                full_hash = hashlib.sha256(inputs.tobytes() + targets.tobytes() + eligible.tobytes()).hexdigest()
                assert full_hash == full_reference_batches[step]
                variant["recorded_batches"].append({"step": step, "sha256": full_hash, "full_batch_exact": True,
                                                   "reference_subset_sha256": reference_hash, "reference_subset_exact": True, "full_candidates": len(inputs)})
            optimizer.zero_grad(set_to_none=True)
            prediction = model(torch.from_numpy(inputs).to(device="cuda", dtype=torch.float32) / 255)
            loss = texture_ranking_loss(prediction, torch.from_numpy(targets).cuda(), torch.from_numpy(eligible).cuda(), lengths, False, plan["temperature_rgb8"])
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss; previous checkpoints retained.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), plan["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            if step % plan["checkpoint_interval"] == 0:
                checkpoint(step, float(loss.detach()))
            elif step % 250 == 0:
                print(json.dumps({"variant": name, "step": step, "full_candidates": len(inputs), "seconds": time.monotonic() - started}), flush=True)
        best = min(variant["history"], key=lambda row: row["validation"]["mean_missing_mae_rgb8"])
        eligible = [row for row in variant["history"] if row["validation"]["all_radius_gates_passed"]]
        quality = min(eligible, key=lambda row: row["validation"]["mean_missing_mae_rgb8"]) if eligible else None
        variant.update(completed=True, best_step=best["step"], best_checkpoint=best["checkpoint"], best_checkpoint_sha256=best["checkpoint_sha256"],
                       quality_selected_step=quality["step"] if quality else None, reference_sampling_sequence_sha256=sequence.hexdigest(), elapsed_seconds=time.monotonic() - started, max_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
        (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        model = optimizer = state = None
        torch.cuda.empty_cache()
    variant = report["variants"][0]
    assert variant["initial_scores_sha256"] == control["initial_scores_sha256"]
    assert variant["reference_sampling_sequence_sha256"] == plan["reference_sampling_sequence_sha256"]
    actual_state = torch.load(OUTPUT / "detail/checkpoint-001000.pt", map_location="cpu", weights_only=True)
    reference_state = torch.load(CONTROL / "full/checkpoint-001000.pt", map_location="cpu", weights_only=True)
    for key in ("numpy_rng", "torch_rng", "cuda_rng"):
        assert equal_state(actual_state[key], reference_state[key])
    report.update(completed=True, identical_initial_predictions=True, reference_subset_batches_exact=True, full_batches_exact=True,
                  group_and_augmentation_rngs_exact=True, reference_sampling_sequence_verified=True,
                  reused_control_history=[row for row in control["history"] if row["step"] <= plan["additional_steps"]])
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"completed": True, "report_sha256": digest(OUTPUT / "report.json")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    prepare() if parser.parse_args().action == "prepare" else run()
