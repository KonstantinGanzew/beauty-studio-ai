"""Matched nonlinear context comparison, with compact RAM inputs and global validation batches."""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch

from beautystudio.model_store import ROOT, digest
from scripts.diagnose_repair_transport import OUTPUT as BASE_DIAGNOSTIC
from training.context_transport_ranker import ARCHITECTURE as CONTEXT_ARCHITECTURE, initialize
from training.focused_transport_ranker import ARCHITECTURE as PARENT_ARCHITECTURE
from training.dense_ranking import sample_candidates, texture_ranking_loss
from training.train import save_checkpoint
from training.train_dense_ranker_v2 import checked as dense_checked, load_cache, measure_dense
from training.train_dense_ranker_v2 import PLAN as DENSE_PLAN, OUTPUT as DENSE_TRAINING
from training.transport_batching import choices_and_scores

PLAN = ROOT / "data/examples/native-context-ranking-training-plan-v1.json"
OUTPUT = ROOT / "runs/native-context-ranking-v1"
PARENT = DENSE_TRAINING / "cost/checkpoint-002000.pt"
PREVIOUS_EVALUATION = ROOT / ".artifacts/native-dense-ranking-evaluation-v1/report.json"
BENCHMARK = ROOT / ".artifacts/native-transport-batching-v1.json"


def prepare():
    previous, manifest = dense_checked(verify_cache=False)
    state = torch.load(PARENT, map_location="cpu", weights_only=True)
    assert state["architecture"] == PARENT_ARCHITECTURE and state["total_steps"] == 13000
    benchmark = json.loads(BENCHMARK.read_text(encoding="utf-8"))
    assert benchmark["passed"] and benchmark["parent_sha256"] == digest(PARENT)
    result = {"protocol": "native-context-ranking-training-v1", "parent_checkpoint_sha256": digest(PARENT),
              "dense_plan_sha256": digest(DENSE_PLAN), "dense_report_sha256": digest(DENSE_TRAINING / "report.json"),
              "previous_evaluation_sha256": digest(PREVIOUS_EVALUATION), "benchmark_sha256": digest(BENCHMARK),
              "initial_steps": 13000, "additional_steps": 3000, "checkpoint_interval": 500,
              "variants": {"control": False, "context": True}, "batch_groups": 16, "sampled_candidates_max": 32,
              "architecture_change": "Add Linear(128,64), SiLU, Linear(64,1) joint inside/ring residual score to the focused parent. Final linear weights/bias start at zero. 24865 versus 33186 parameters.",
              "initialization": "Same full parent weights, both parent AdamW groups and all RNG states. New context branch uses a fixed CPU seed and a fresh third AdamW group. Initial logits must match exactly between variants. Global gradient clipping can differ once the new branch receives gradients.",
              "new_branch_seed": 20261222, "sampling": previous["sampling"], "augmentation": previous["augmentation"],
              "loss": "Both variants use ordinary equal-group soft-label cross entropy softmax(-cost). Same target-assisted training subset as the previous experiment; all validation candidates scored.",
              "precision": previous["precision"], "temperature_rgb8": 1., "gradient_clip": 1., "threads": 2,
              "inference_chunk": 384, "optimizer": "Restore both parent groups unchanged, lr .0003 and weight decay .0001; new branch same settings.",
              "selection": previous["selection"], "gates": previous["gates"], "train_groups": manifest["train_groups"],
              "code_sha256": {name: digest(ROOT / name) for name in ("training/context_transport_ranker.py", "training/transport_batching.py", "training/train_context_ranker.py")},
              "limitations": ["Same development cohort used repeatedly for architecture and checkpoint selection; no independent quality claim.",
                              "Synthetic hidden-pixel reconstruction, not professional beauty after images.",
                              "This isolates an added nonlinear scoring head, not a new restoration network or automated defect detector.",
                              "No Photoshop runtime validation or product release in this experiment."],
              "production_enabled": False, "professional_quality_verified": False}
    with PLAN.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN), "steps_per_variant": result["additional_steps"]}))


def checked(verify_cache=True):
    _, manifest = dense_checked(verify_cache=verify_cache)
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    for path, key in ((PARENT, "parent_checkpoint_sha256"), (DENSE_PLAN, "dense_plan_sha256"),
                      (DENSE_TRAINING / "report.json", "dense_report_sha256"),
                      (PREVIOUS_EVALUATION, "previous_evaluation_sha256"), (BENCHMARK, "benchmark_sha256")):
        assert digest(path) == plan[key]
    for path, checksum in plan["code_sha256"].items():
        assert digest(ROOT / path) == checksum
    return plan, manifest


def run():
    plan, manifest = checked()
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
    OUTPUT.mkdir(exist_ok=False)
    report = {"plan_sha256": digest(PLAN), "completed": False, "variants": [], "device": torch.cuda.get_device_name(),
              "cudnn_allow_tf32": False, "matmul_allow_tf32": False, "production_enabled": False,
              "professional_quality_verified": False, "reserved_test_images_opened": False}
    for name, context in plan["variants"].items():
        state = torch.load(PARENT, map_location="cpu", weights_only=True)
        model, optimizer = initialize(state, context, seed=plan["new_branch_seed"])
        architecture = CONTEXT_ARCHITECTURE if context else PARENT_ARCHITECTURE
        assert all(g["lr"] == .0003 and g["weight_decay"] == .0001 for g in optimizer.param_groups)
        rng = np.random.default_rng()
        rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        folder = OUTPUT / name
        folder.mkdir()
        variant = {"name": name, "architecture": architecture, "context": context, "completed": False,
                   "parameter_count": sum(p.numel() for p in model.parameters()), "history": [], "recorded_batches": []}
        report["variants"].append(variant)
        sequence = hashlib.sha256()
        started = time.monotonic()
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
            for _ in range(plan["batch_groups"]):
                index = train_indices[int(rng.integers(len(train_indices)))]
                group = manifest["groups"][index]
                a, b = group["start"], group["start"] + group["count"]
                picked = sample_candidates(costs[a:b], feasible[a:b], rng, plan["sampled_candidates_max"])
                inputs = data[a + picked]
                flip, turns = bool(rng.integers(2)), int(rng.integers(4))
                sequence.update(np.asarray([index, flip, turns, len(picked), *picked], dtype="<i8").tobytes())
                if flip:
                    inputs = inputs[:, :, :, ::-1]
                batch.append(np.rot90(inputs, turns, axes=(2, 3)))
                labels.append(costs[a + picked])
                allowed.append(feasible[a + picked])
                lengths.append(len(picked))
            inputs = np.concatenate(batch)
            targets, eligible = np.concatenate(labels), np.concatenate(allowed)
            if step == 1 or step % plan["checkpoint_interval"] == 0:
                variant["recorded_batches"].append({"step": step, "sha256": hashlib.sha256(inputs.tobytes() + targets.tobytes() + eligible.tobytes()).hexdigest()})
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
        best = min(variant["history"], key=lambda row: row["validation"]["mean_missing_mae_rgb8"])
        eligible = [row for row in variant["history"] if row["validation"]["all_radius_gates_passed"]]
        quality = min(eligible, key=lambda row: row["validation"]["mean_missing_mae_rgb8"]) if eligible else None
        variant.update(completed=True, best_step=best["step"], best_checkpoint=best["checkpoint"], best_checkpoint_sha256=best["checkpoint_sha256"],
                       quality_selected_step=quality["step"] if quality else None, training_sequence_sha256=sequence.hexdigest(), elapsed_seconds=time.monotonic() - started)
        (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        model = optimizer = state = None
        torch.cuda.empty_cache()
    a, b = report["variants"]
    assert a["initial_scores_sha256"] == b["initial_scores_sha256"] and a["history"][0]["validation"] == b["history"][0]["validation"]
    assert a["training_sequence_sha256"] == b["training_sequence_sha256"] and a["recorded_batches"] == b["recorded_batches"]
    report.update(completed=True, identical_initial_predictions=True, identical_training_sequences=True)
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"completed": True, "report_sha256": digest(OUTPUT / "report.json")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    prepare() if parser.parse_args().action == "prepare" else run()
