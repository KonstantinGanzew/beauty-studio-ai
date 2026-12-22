"""Matched continuation controls: unchanged objective versus added internal-detail energy."""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch

from beautystudio.model_store import ROOT, digest
from training.local_repair import LocalRepairNet, repair_loss
from training.repair_data import sample_patch
from training.repair_texture import tensor_observations, texture_energy_loss
from training.train import save_checkpoint
from training.train_local_repair import PLAN as PARENT_PLAN, OUTPUT as PARENT, checked_plan as parent_plan, load_data, tensors

PLAN = ROOT / "data/examples/native-repair-texture-plan-v1.json"
OUTPUT = ROOT / "runs/native-repair-texture-v1"


def prepare():
    parent, _ = parent_plan()
    trained = json.loads((PARENT / "report.json").read_text(encoding="utf-8"))
    assert trained["completed"] and trained["best_step"] == 6000
    result = {"protocol": "native-repair-texture-continuation-v1", "parent_plan_sha256": digest(PARENT_PLAN),
              "parent_report_sha256": digest(PARENT / "report.json"), "initial_checkpoint": trained["best_checkpoint"],
              "initial_checkpoint_sha256": trained["best_checkpoint_sha256"], "initial_steps": 6000,
              "additional_steps": 6000, "checkpoint_interval": 500, "variants": {"continuation": 0., "energy": .02},
              "texture_floor": 1 / 255, "gradient_weight": parent["gradient_weight"], "batch": parent["batch"],
              "crop": parent["crop"], "gradient_clip": parent["gradient_clip"], "device": "cuda", "threads": 2,
              "optimizer": "Restore identical AdamW state and RNGs from the shared 6000-step checkpoint; no LR reset.",
              "objective": "Original masked RGB L1 + 0.2 boundary/interior gradient error, plus lambda * mean squared log ratio of predicted/target internal absolute gradients, floor=1/255.",
              "selection": "Retain all checkpoints. Record minimum validation MAE, minimum aggregate texture deviation, and minimum MAE among checkpoints passing all prior radius gates (may be absent).",
              "gates": parent["comparison_gates"], "source_summary_sha256": digest(ROOT / "docs/results/native-repair-v1.json"),
              "flat_controls": {"colours": [[60, 40, 30], [100, 75, 60], [145, 110, 90], [185, 145, 120], [220, 185, 165], [150, 150, 150]],
                                "radii": [3, 6, 12], "centers_xy": [[128, 128], [256, 256], [384, 384]],
                                "purpose": "Post-selection artifact controls only; no training or checkpoint selection from these targets."},
              "code_sha256": {name: digest(ROOT / name) for name in ("training/repair_texture.py", "training/train_repair_texture.py")},
              "limitations": parent["limitations"] + ["Gradient-energy matching can reward incorrect detail; paired RGB/gradient errors, flat controls and visual review remain necessary."],
              "professional_targets": False, "production_enabled": False}
    if PLAN.exists():
        if json.loads(PLAN.read_text(encoding="utf-8")) != result:
            raise ValueError("Existing continuation plan differs.")
    else:
        with PLAN.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN)}))


def checked_plan():
    parent, manifest = parent_plan()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    assert digest(PARENT_PLAN) == plan["parent_plan_sha256"] and digest(PARENT / "report.json") == plan["parent_report_sha256"]
    assert digest(PARENT / plan["initial_checkpoint"]) == plan["initial_checkpoint_sha256"]
    assert digest(ROOT / "docs/results/native-repair-v1.json") == plan["source_summary_sha256"]
    for path, checksum in plan["code_sha256"].items():
        assert digest(ROOT / path) == checksum
    return plan, parent, manifest


def evaluate(model, validation, baseline, gates):
    rows = []
    model.eval()
    with torch.inference_mode():
        for identifier, radius, target, holes in validation:
            image, mask = tensors(target, holes, "cuda")
            restored = model(image, mask)
            metrics = tensor_observations(image, restored, mask)
            assert metrics["outside_max_rgb8"] == 0
            rows.append({"id": identifier, "radius": radius, **metrics})
    model.train()
    groups = {}
    for radius in (3, 6, 12):
        selected = [row for row in rows if row["radius"] == radius]
        groups[str(radius)] = {key: float(np.mean([row[key] for row in selected])) for key in (
            "missing_mae_rgb8", "gradient_error_rgb8", "gradient_energy_ratio")}
        group, base = groups[str(radius)], baseline[str(radius)]
        group["passed"] = (group["missing_mae_rgb8"] <= base["missing_mae_rgb8"] * gates["each_radius_mae_ratio_max"]
                            and group["gradient_error_rgb8"] <= base["gradient_error_rgb8"] * gates["each_radius_gradient_error_ratio_max"]
                            and gates["each_radius_gradient_energy_ratio_min"] <= group["gradient_energy_ratio"] <= gates["each_radius_gradient_energy_ratio_max"])
    return {"rows": rows, "radii": groups, "mean_missing_mae_rgb8": float(np.mean([row["missing_mae_rgb8"] for row in rows])),
            "texture_deviation": float(np.mean([np.log(max(group["gradient_energy_ratio"], 1e-8)) ** 2 for group in groups.values()])),
            "all_radius_gates_passed": all(group["passed"] for group in groups.values())}


def run():
    plan, parent, manifest = checked_plan()
    if not torch.cuda.is_available():
        raise RuntimeError("The frozen training protocol requires CUDA.")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(plan["threads"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    train, validation = load_data(manifest)
    baseline = json.loads((ROOT / "docs/results/native-repair-v1.json").read_text(encoding="utf-8"))["reports"]["lama"]["variants"]
    OUTPUT.mkdir(parents=True, exist_ok=False)
    report = {"plan_sha256": digest(PLAN), "completed": False, "variants": [], "reserved_test_images_opened": False,
              "professional_quality_verified": False, "production_enabled": False,
              "device": torch.cuda.get_device_name(), "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32}
    for name, strength in plan["variants"].items():
        state = torch.load(PARENT / plan["initial_checkpoint"], map_location="cpu", weights_only=True)
        model = LocalRepairNet().cuda()
        model.load_state_dict(state["model"], strict=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=parent["lr"], weight_decay=parent["weight_decay"])
        optimizer.load_state_dict(state["optimizer"])
        rng = np.random.default_rng()
        rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        folder = OUTPUT / name
        folder.mkdir()
        variant = {"name": name, "texture_weight": strength, "completed": False, "history": [], "batch_checksums": []}
        report["variants"].append(variant)
        data_stream = hashlib.sha256()
        start = time.perf_counter()

        def checkpoint(step, loss=None):
            scores = evaluate(model, validation, baseline, plan["gates"])
            path = folder / f"checkpoint-{step:06d}.pt"
            assert not path.exists()
            save_checkpoint(path, {"plan_sha256": digest(PLAN), "variant": name, "step": step, "total_steps": step + plan["initial_steps"],
                                   "model": model.state_dict(), "optimizer": optimizer.state_dict(), "numpy_rng": rng.bit_generator.state,
                                   "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()})
            variant["history"].append({"step": step, "total_steps": step + plan["initial_steps"], "last_loss": loss,
                                       "validation": scores, "elapsed_seconds": time.perf_counter() - start,
                                       "checkpoint": path.name, "checkpoint_sha256": digest(path)})
            (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps({"variant": name, "additional_step": step, "mae_rgb8": scores["mean_missing_mae_rgb8"],
                              "energy_ratios": {key: row["gradient_energy_ratio"] for key, row in scores["radii"].items()},
                              "passed": scores["all_radius_gates_passed"], "elapsed_seconds": time.perf_counter() - start}), flush=True)

        checkpoint(0)
        for step in range(1, plan["additional_steps"] + 1):
            samples = [sample_patch(*train[int(rng.integers(len(train)))], rng, plan["crop"]) for _ in range(plan["batch"])]
            images_raw = np.stack([row[0].transpose(2, 0, 1) for row in samples])
            holes_raw = np.stack([row[1] for row in samples])[:, None]
            data_stream.update(images_raw.tobytes())
            data_stream.update(holes_raw.tobytes())
            if step == 1 or step % plan["checkpoint_interval"] == 0:
                checksum = hashlib.sha256(images_raw.tobytes() + holes_raw.tobytes()).hexdigest()
                variant["batch_checksums"].append({"step": step, "sha256": checksum})
            images = torch.from_numpy(images_raw).float().cuda() / 255
            holes = torch.from_numpy(holes_raw.astype(np.float32)).cuda()
            optimizer.zero_grad(set_to_none=True)
            restored = model(images, holes)
            loss = repair_loss(restored, images, holes, plan["gradient_weight"])
            if strength:
                loss = loss + strength * texture_energy_loss(restored, images, holes, plan["texture_floor"])
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite continuation loss; previous checkpoints retained.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), plan["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            if step % plan["checkpoint_interval"] == 0:
                checkpoint(step, float(loss.detach()))
        best_rgb = min(variant["history"], key=lambda row: row["validation"]["mean_missing_mae_rgb8"])
        best_texture = min(variant["history"], key=lambda row: row["validation"]["texture_deviation"])
        eligible = [row for row in variant["history"] if row["validation"]["all_radius_gates_passed"]]
        quality = min(eligible, key=lambda row: row["validation"]["mean_missing_mae_rgb8"]) if eligible else None
        variant.update(completed=True, best_rgb_step=best_rgb["step"], best_texture_step=best_texture["step"],
                       quality_selected_step=quality["step"] if quality else None, elapsed_seconds=time.perf_counter() - start,
                       training_stream_sha256=data_stream.hexdigest())
        (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        model = optimizer = state = None
        torch.cuda.empty_cache()
    assert report["variants"][0]["batch_checksums"] == report["variants"][1]["batch_checksums"]
    assert report["variants"][0]["training_stream_sha256"] == report["variants"][1]["training_stream_sha256"]
    assert report["variants"][0]["history"][0]["validation"] == report["variants"][1]["history"][0]["validation"]
    report["matched_initial_validation"] = report["matched_recorded_batches"] = True
    report["completed"] = True
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"completed": True, "report_sha256": digest(OUTPUT / "report.json")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    prepare() if parser.parse_args().action == "prepare" else run()
