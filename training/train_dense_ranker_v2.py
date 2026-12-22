"""Matched dense-donor adaptation using byte-exact compact in-memory features."""
import argparse
import hashlib
import json
import os
import time

import numpy as np
from PIL import Image
import torch

from beautystudio.model_store import ROOT, digest
from scripts.diagnose_dense_transport import OUTPUT as DIAGNOSTIC, SUMMARY as DENSE_SUMMARY
from scripts.diagnose_repair_transport import OUTPUT as BASE_DIAGNOSTIC
from scripts.prepare_dense_training import checked as data_checked, PLAN as DATA_PLAN, OUTPUT as CACHE
from training.data import local_path, read_rgb
from training.compact_donors import CompactDonors
from scripts.prepare_compact_donors import OUTPUT as COMPACT, PLAN as COMPACT_PLAN, checked as compact_checked
from training.dense_ranking import initialize, sample_candidates, texture_ranking_loss
from training.focused_transport_ranker import ARCHITECTURE
from training.train import save_checkpoint
from training.train_local_repair import DATA
from training.train_transport_ranker import measure

PLAN = ROOT / "data/examples/native-dense-ranking-training-plan-v2.json"
OUTPUT = ROOT / "runs/native-dense-ranking-v2"
PARENT = ROOT / "runs/native-transport-focus-v1/focused/checkpoint-005500.pt"


def prepare():
    data_checked()
    compact_checked()
    manifest = json.loads((CACHE / "manifest.json").read_text(encoding="utf-8"))
    state = torch.load(PARENT, map_location="cpu", weights_only=True)
    assert state["architecture"] == ARCHITECTURE and state["total_steps"] == 11000
    packed = json.loads((COMPACT / "manifest.json").read_text(encoding="utf-8"))
    assert packed["all_candidate_bytes_exact"] and packed["source_manifest_sha256"] == digest(CACHE / "manifest.json")
    previous_report = ROOT / "runs/native-dense-ranking-v1/report.json"
    interrupted = json.loads(previous_report.read_text(encoding="utf-8")) if previous_report.exists() else None
    original_plan = ROOT / "data/examples/native-dense-ranking-training-plan-v1.json"
    previous = json.loads((ROOT / "data/examples/native-transport-focus-plan-v1.json").read_text(encoding="utf-8"))
    result = {"protocol": "native-dense-ranking-training-v2", "architecture": ARCHITECTURE,
              "compact_plan_sha256": digest(COMPACT_PLAN), "compact_manifest_sha256": digest(COMPACT / "manifest.json"),
              "compact_payload_bytes": packed["compact_payload_bytes"], "original_payload_bytes": packed["original_bytes"],
              "interrupted_report_sha256": digest(previous_report) if interrupted else None,
              "initial_reference_scores_sha256": interrupted["variants"][0]["initial_scores_sha256"] if interrupted else None,
              "original_training_plan_sha256": digest(original_plan) if original_plan.exists() else None,
              "acceleration": "Lossless compact RAM representation only. Restart both matched variants from the same parent; reproduce original initial scores. No changes to inputs, labels, sampling, training budget or gates.",
              "data_plan_sha256": digest(DATA_PLAN), "data_manifest_sha256": digest(CACHE / "manifest.json"),
              "parent_checkpoint_sha256": digest(PARENT), "dense_summary_sha256": digest(DENSE_SUMMARY),
              "initial_steps": 11000, "additional_steps": 3000, "checkpoint_interval": 500,
              "variants": {"cost": False, "texture": True}, "batch_groups": 16, "sampled_candidates_max": 32,
              "sampling": "Same training-only subset for both variants: minimum-cost candidate, minimum-cost texture-feasible candidate if any, random distinct others up to 32; original order retained. All candidates used for development inference.",
              "loss": "Equal group-weight soft-label cross entropy, softmax(-cost / 1). Texture variant excludes infeasible targets from the target distribution when at least one is feasible; otherwise ordinary costs. No feasibility labels at inference.",
              "initialization": "Same focused model, both AdamW parameter groups and all RNG states from 0.42 checkpoint +5500. Inputs, sampled candidates and augmentation sequence matched.",
              "precision": "Float32, cuDNN/matmul TF32 disabled, deterministic algorithms.",
              "temperature_rgb8": 1., "gradient_clip": 1., "threads": 2, "inference_chunk": 96,
              "optimizer": "Restore both parent AdamW groups unchanged (lr 0.0003, weight decay 0.0001).",
              "selection": previous["selection"], "augmentation": previous["augmentation"], "gates": previous["gates"],
              "code_sha256": {name: digest(ROOT / name) for name in ("training/dense_ranking.py", "training/train_dense_ranker_v2.py", "training/focused_transport_ranker.py", "training/compact_donors.py")},
              "train_groups": manifest["train_groups"], "limitations": ["Same development cohort used for checkpoint selection; no independent final quality test.",
              "Synthetic hidden-pixel reconstruction, not professional beauty after images.", "A short matched adaptation experiment, not evidence that longer training cannot improve.",
              "Training-only target-assisted sampling deliberately includes good donors. It is not an inference operation."],
              "production_enabled": False, "professional_quality_verified": False}
    with PLAN.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN), "steps_per_variant": 3000}))


def checked(verify_cache=True):
    data_checked()
    compact_checked()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    assert digest(DATA_PLAN) == plan["data_plan_sha256"] and digest(CACHE / "manifest.json") == plan["data_manifest_sha256"]
    assert digest(PARENT) == plan["parent_checkpoint_sha256"] and digest(DENSE_SUMMARY) == plan["dense_summary_sha256"]
    for path, checksum in plan["code_sha256"].items():
        assert digest(ROOT / path) == checksum
    manifest = json.loads((CACHE / "manifest.json").read_text(encoding="utf-8"))
    for name in ("costs", "texture"):
        assert digest(CACHE / (name + ".npy")) == manifest[name + "_sha256"]
    assert (CACHE / "inputs.bin").stat().st_size == int(np.prod(manifest["inputs_shape"]))
    assert digest(COMPACT_PLAN) == plan["compact_plan_sha256"] and digest(COMPACT / "manifest.json") == plan["compact_manifest_sha256"]
    if plan["original_training_plan_sha256"]:
        assert digest(ROOT / "data/examples/native-dense-ranking-training-plan-v1.json") == plan["original_training_plan_sha256"]
    if plan["interrupted_report_sha256"]:
        assert digest(ROOT / "runs/native-dense-ranking-v1/report.json") == plan["interrupted_report_sha256"]
    packed = json.loads((COMPACT / "manifest.json").read_text(encoding="utf-8"))
    assert packed["source_manifest_sha256"] == plan["data_manifest_sha256"] and packed["source_inputs_sha256"] == manifest["inputs_sha256"]
    if verify_cache:
        for name in ("bases", "pixels", "known"):
            assert digest(COMPACT / (name + ".bin")) == packed[name + "_sha256"]
    return plan, manifest


def load_cache(manifest):
    data = CompactDonors(COMPACT)
    assert data.shape == tuple(manifest["inputs_shape"])
    costs = np.load(CACHE / "costs.npy", mmap_mode="r", allow_pickle=False)
    feasible = np.load(CACHE / "texture.npy", mmap_mode="r", allow_pickle=False)
    assert feasible.dtype == bool and len(data) == len(costs) == len(feasible)
    validation, originals = [], {}
    for case in manifest["validation_cases"]:
        if case["id"] not in originals:
            path = local_path(DATA, case["target"])
            assert digest(path) == case["target_sha256"]
            originals[case["id"]] = read_rgb(path)
        path = local_path(DATA, case["mask"])
        assert digest(path) == case["mask_sha256"]
        validation.append((case, originals[case["id"]], np.asarray(Image.open(path)) > 0))
    return data, costs, feasible, validation


def choices_and_scores(model, manifest, data, device="cuda", chunk=96):
    choices, scores = {}, {}
    model.eval()
    with torch.inference_mode():
        for i, group in enumerate(manifest["groups"]):
            if group["split"] != "val":
                continue
            blocks = []
            for start in range(0, group["count"], chunk):
                view = np.array(data[group["start"] + start:group["start"] + min(start + chunk, group["count"])])
                blocks.append(model(torch.from_numpy(view).to(device=device, dtype=torch.float32) / 255).cpu().numpy())
            values = np.concatenate(blocks)
            assert np.isfinite(values).all()
            choices[i], scores[i] = int(values.argmax()), values.tolist()
    return choices, scores


def measure_dense(choices, manifest, data, costs, feasible, validation, baseline, gates):
    result = measure(choices, manifest, data, costs, validation, baseline, gates)
    result["texture_feasible_choice_fraction"] = float(np.mean([feasible[manifest["groups"][i]["start"] + choice] for i, choice in choices.items()]))
    return result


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
    dense = json.loads((DIAGNOSTIC / "report.json").read_text(encoding="utf-8"))
    reference = {(row["id"], row["radius"]): row for row in dense["rows"] if row["mode"] == "neural-frozen"}
    reference_scores = {(case["id"], case["radius"], i): c["dml_scores"] for case in dense["cases"] for i, c in enumerate(case["components"])}
    train_indices = [i for i, g in enumerate(manifest["groups"]) if g["split"] == "train"]
    OUTPUT.mkdir(exist_ok=False)
    report = {"plan_sha256": digest(PLAN), "completed": False, "variants": [], "device": torch.cuda.get_device_name(),
              "cudnn_allow_tf32": False, "matmul_allow_tf32": False, "production_enabled": False,
              "professional_quality_verified": False, "reserved_test_images_opened": False}
    for name, constrained in plan["variants"].items():
        state = torch.load(PARENT, map_location="cpu", weights_only=True)
        model, optimizer = initialize(state)
        assert all(g["lr"] == .0003 and g["weight_decay"] == .0001 for g in optimizer.param_groups)
        rng = np.random.default_rng()
        rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        folder = OUTPUT / name
        folder.mkdir()
        variant = {"name": name, "architecture": ARCHITECTURE, "constrained": constrained, "completed": False,
                   "parameter_count": sum(p.numel() for p in model.parameters()), "history": [], "recorded_batches": []}
        report["variants"].append(variant)
        sequence = hashlib.sha256()
        started = time.monotonic()
        def checkpoint(step, loss=None):
            choices, scores = choices_and_scores(model, manifest, data, chunk=plan["inference_chunk"])
            measured = measure_dense(choices, manifest, data, costs, feasible, validation, base, plan["gates"])
            if step == 0:
                assert all(row["choices"] == reference[(row["id"], row["radius"])]["choices"] and row["metrics"] == reference[(row["id"], row["radius"])]["metrics"] for row in measured["rows"])
                max_error = max(float(np.max(np.abs(np.asarray(score) - reference_scores[(manifest["groups"][i]["id"], manifest["groups"][i]["radius"], manifest["groups"][i]["component"])]))) for i, score in scores.items())
                assert max_error < .001
                variant["initial_dml_score_max_abs"] = max_error
                variant["initial_scores_sha256"] = hashlib.sha256(np.concatenate([np.asarray(scores[i], dtype="<f4") for i in sorted(scores)]).tobytes()).hexdigest()
                if plan["initial_reference_scores_sha256"]:
                    assert variant["initial_scores_sha256"] == plan["initial_reference_scores_sha256"]
            path = folder / f"checkpoint-{step:06d}.pt"
            save_checkpoint(path, {"plan_sha256": digest(PLAN), "architecture": ARCHITECTURE, "variant": name,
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
            loss = texture_ranking_loss(prediction, torch.from_numpy(targets).cuda(), torch.from_numpy(eligible).cuda(), lengths, constrained, plan["temperature_rgb8"])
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
