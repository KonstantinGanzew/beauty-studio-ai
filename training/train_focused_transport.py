"""Matched donor-ranker continuations with and without insertion/ring feature pooling."""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch

from beautystudio.model_store import ROOT, digest
from scripts.diagnose_repair_transport import OUTPUT as DIAGNOSTIC
from training.focused_transport_ranker import ARCHITECTURE, initialize
from training.train import save_checkpoint
from training.train_transport_ranker import (OUTPUT as PARENT, PLAN as PARENT_PLAN, checked as parent_checked,
                                             load_cache, choices_and_scores, measure)
from training.transport_ranker import ARCHITECTURE as PARENT_ARCHITECTURE, ranking_loss

PLAN = ROOT / "data/examples/native-transport-focus-plan-v1.json"
OUTPUT = ROOT / "runs/native-transport-focus-v1"


def prepare():
    parent, _ = parent_checked()
    trained = json.loads((PARENT / "report.json").read_text(encoding="utf-8"))
    assert trained["completed"] and trained["best_step"] == 5500
    result = {"protocol": "native-transport-focus-continuation-v1", "parent_plan_sha256": digest(PARENT_PLAN),
              "parent_report_sha256": digest(PARENT / "report.json"), "parent_summary_sha256": digest(ROOT / "docs/results/transport-ranking-v1.json"),
              "initial_checkpoint": trained["best_checkpoint"], "initial_checkpoint_sha256": trained["best_checkpoint_sha256"],
              "initial_steps": 5500, "additional_steps": 6000, "checkpoint_interval": 500,
              "variants": {"continuation": PARENT_ARCHITECTURE, "focused": ARCHITECTURE},
              "initialization": "Same parent encoder/global head, shared AdamW moments and RNGs. Focused branch adds 128 zero-initialized weights with fresh optimizer state; initial scores must be identical.",
              "focus": "Separate weighted means of 6x6 learned feature map over the downsampled hole and two-pixel observed ring; global branch preserved.",
              "precision": "Float32 tensors; cuDNN and matmul TF32 disabled for both training and evaluation.",
              "batch_groups": parent["batch_groups"], "lr": parent["lr"], "weight_decay": parent["weight_decay"],
              "gradient_clip": parent["gradient_clip"], "temperature_rgb8": parent["temperature_rgb8"], "threads": 2,
              "gates": parent["gates"], "selection": parent["selection"], "augmentation": parent["augmentation"],
              "code_sha256": {name: digest(ROOT / name) for name in ("training/focused_transport_ranker.py", "training/train_focused_transport.py")},
              "limitations": parent["limitations"], "production_enabled": False, "professional_quality_verified": False}
    with PLAN.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN)}))


def checked():
    _, manifest = parent_checked()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    assert digest(PARENT_PLAN) == plan["parent_plan_sha256"] and digest(PARENT / "report.json") == plan["parent_report_sha256"]
    assert digest(PARENT / plan["initial_checkpoint"]) == plan["initial_checkpoint_sha256"]
    assert digest(ROOT / "docs/results/transport-ranking-v1.json") == plan["parent_summary_sha256"]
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
    data, labels, validation = load_cache(manifest)
    baseline = json.loads((DIAGNOSTIC / "report.json").read_text(encoding="utf-8"))["baseline_radii"]
    prior = json.loads((ROOT / "docs/results/transport-ranking-v1.json").read_text(encoding="utf-8"))
    prior_fp32 = next(row for row in prior["runtime"] if row["name"] == "torch-cuda")
    prior_choices = {(row["id"], row["radius"]): row["choices"] for row in prior_fp32["rows"]}
    train_indices = [i for i, group in enumerate(manifest["groups"]) if group["split"] == "train"]
    OUTPUT.mkdir(exist_ok=False)
    report = {"plan_sha256": digest(PLAN), "completed": False, "variants": [], "device": torch.cuda.get_device_name(),
              "cudnn_allow_tf32": False, "matmul_allow_tf32": False, "production_enabled": False,
              "professional_quality_verified": False, "reserved_test_images_opened": False}
    for name, architecture in plan["variants"].items():
        state = torch.load(PARENT / plan["initial_checkpoint"], map_location="cpu", weights_only=True)
        model, optimizer = initialize(state, name == "focused", plan["lr"], plan["weight_decay"], "cuda")
        rng = np.random.default_rng()
        rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        folder = OUTPUT / name
        folder.mkdir()
        variant = {"name": name, "architecture": architecture, "parameter_count": sum(p.numel() for p in model.parameters()),
                   "completed": False, "history": [], "recorded_batches": []}
        report["variants"].append(variant)
        sequence = hashlib.sha256()
        start = time.perf_counter()

        def checkpoint(step, loss=None):
            choices, scores = choices_and_scores(model, manifest, data)
            values = measure(choices, manifest, data, labels, validation, baseline, plan["gates"])
            if step == 0:
                assert all(row["choices"] == prior_choices[(row["id"], row["radius"])] for row in values["rows"])
                assert values["mean_missing_mae_rgb8"] == prior_fp32["mean_missing_mae_rgb8"]
                variant["initial_scores_sha256"] = hashlib.sha256(np.concatenate([np.asarray(scores[i], dtype="<f4") for i in sorted(scores)]).tobytes()).hexdigest()
            path = folder / f"checkpoint-{step:06d}.pt"
            save_checkpoint(path, {"plan_sha256": digest(PLAN), "architecture": architecture, "variant": name,
                                   "step": step, "total_steps": step + plan["initial_steps"], "model": model.state_dict(),
                                   "optimizer": optimizer.state_dict(), "numpy_rng": rng.bit_generator.state,
                                   "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()})
            variant["history"].append({"step": step, "total_steps": step + plan["initial_steps"], "last_loss": loss,
                                       "validation": values, "checkpoint": path.name, "checkpoint_sha256": digest(path),
                                       "elapsed_seconds": time.perf_counter() - start})
            (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps({"variant": name, "additional_step": step, "mae_rgb8": values["mean_missing_mae_rgb8"],
                              "regret_rgb8": values["mean_component_cost_regret_rgb8"], "passed": values["all_radius_gates_passed"],
                              "seconds": time.perf_counter() - start}), flush=True)
            model.train()

        checkpoint(0)
        for step in range(1, plan["additional_steps"] + 1):
            batch, costs, lengths, sampled = [], [], [], []
            for _ in range(plan["batch_groups"]):
                index = train_indices[int(rng.integers(len(train_indices)))]
                group = manifest["groups"][index]
                inputs = data[group["start"]:group["start"] + group["count"]]
                flip, turns = bool(rng.integers(2)), int(rng.integers(4))
                sampled.append([index, flip, turns])
                if flip:
                    inputs = inputs[:, :, :, ::-1]
                batch.append(np.rot90(inputs, turns, axes=(2, 3)))
                costs.append(labels[group["start"]:group["start"] + group["count"]])
                lengths.append(group["count"])
            sequence.update(np.asarray(sampled, dtype="<i8").tobytes())
            if step == 1 or step % plan["checkpoint_interval"] == 0:
                variant["recorded_batches"].append({"step": step, "sha256": hashlib.sha256(np.concatenate(batch).tobytes() + np.concatenate(costs).tobytes()).hexdigest()})
            inputs = torch.from_numpy(np.concatenate(batch)).float().cuda() / 255
            targets = torch.from_numpy(np.concatenate(costs)).float().cuda()
            optimizer.zero_grad(set_to_none=True)
            loss = ranking_loss(model(inputs), targets, lengths, plan["temperature_rgb8"])
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite continuation loss; previous checkpoints retained.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), plan["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            if step % plan["checkpoint_interval"] == 0:
                checkpoint(step, float(loss.detach()))
        best = min(variant["history"], key=lambda row: row["validation"]["mean_missing_mae_rgb8"])
        eligible = [row for row in variant["history"] if row["validation"]["all_radius_gates_passed"]]
        quality = min(eligible, key=lambda row: row["validation"]["mean_missing_mae_rgb8"]) if eligible else None
        variant.update(completed=True, best_step=best["step"], best_checkpoint=best["checkpoint"],
                       best_checkpoint_sha256=best["checkpoint_sha256"], quality_selected_step=quality["step"] if quality else None,
                       training_sequence_sha256=sequence.hexdigest(), elapsed_seconds=time.perf_counter() - start)
        (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        model = optimizer = state = None
        torch.cuda.empty_cache()
    a, b = report["variants"]
    assert a["initial_scores_sha256"] == b["initial_scores_sha256"]
    assert a["history"][0]["validation"] == b["history"][0]["validation"]
    assert a["training_sequence_sha256"] == b["training_sequence_sha256"] and a["recorded_batches"] == b["recorded_batches"]
    report.update(completed=True, identical_initial_predictions=True, identical_training_sequences=True)
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"completed": True, "report_sha256": digest(OUTPUT / "report.json")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    prepare() if parser.parse_args().action == "prepare" else run()
