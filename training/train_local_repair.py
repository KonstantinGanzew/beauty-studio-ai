"""Train a native missing-pixel restoration network; preserve every selection checkpoint."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from beautystudio.model_store import ROOT, digest
from scripts.prepare_local_repair import OUTPUT as DATA, PLAN as DATA_PLAN
from training.data import local_path, read_rgb
from training.local_repair import ARCHITECTURE, LocalRepairNet, repair_loss
from training.repair_data import sample_patch
from training.train import save_checkpoint

PLAN = ROOT / "data/examples/native-repair-training-plan-v1.json"
OUTPUT = ROOT / "runs/native-repair-v1"


def prepare():
    manifest_path = DATA / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["complete"] and manifest["plan_sha256"] == digest(DATA_PLAN)
    assert sum(row["split"] == "train" for row in manifest["samples"]) == 1024
    assert sum(row["split"] == "val" for row in manifest["samples"]) == 64
    result = {"protocol": "native-masked-repair-training-v1", "architecture": ARCHITECTURE,
              "data_manifest_sha256": digest(manifest_path), "data_plan_sha256": digest(DATA_PLAN),
              "steps": 6000, "checkpoint_interval": 500, "batch": 16, "crop": 128, "lr": .0002,
              "weight_decay": .0001, "gradient_weight": .2, "gradient_clip": 1., "seed": 20261222,
              "device": "cuda", "precision": "float32", "threads": 2,
              "selection": "Lowest mean per-case missing-pixel MAE on the 192 fixed development masks, including step zero. No test access.",
              "baseline": "Pinned production LaMa at native 512, same visible pixels and binary holes. Evaluate RGB MAE and interior gradient error/energy.",
              "comparison_gates": {"each_radius_mae_ratio_max": .95, "each_radius_gradient_error_ratio_max": 1.05,
                                   "each_radius_gradient_energy_ratio_min": .85, "each_radius_gradient_energy_ratio_max": 1.15,
                                   "outside_max_rgb8": 0},
              "professional_targets": False, "production_enabled": False,
              "code_sha256": {name: digest(ROOT / name) for name in (
                  "training/local_repair.py", "training/repair_data.py", "training/train_local_repair.py")},
              "limitations": ["Randomly hidden original pixels are self-supervised reconstruction, not blemish removal ground truth.",
                              "Existing blemishes remain part of the original target; source skin labels are not expert clean-skin labels.",
                              "Development subjects were used by prior project experiments; no claim of an independent final quality test.",
                              "Native source JPEG may already lack pore detail; gradient statistics do not prove natural texture or identity preservation.",
                              "Known hole masks are given; automatic defect recognition is not solved."]}
    if PLAN.exists():
        if json.loads(PLAN.read_text(encoding="utf-8")) != result:
            raise ValueError("Training plan differs.")
    else:
        with PLAN.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN), "training_patches": 1024, "validation_cases": 192}))


def checked_plan():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    assert digest(DATA / "manifest.json") == plan["data_manifest_sha256"] and digest(DATA_PLAN) == plan["data_plan_sha256"]
    for path, checksum in plan["code_sha256"].items():
        assert digest(ROOT / path) == checksum
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    for row in manifest["license_files"]:
        assert digest(local_path(DATA, row["path"])) == row["sha256"]
    return plan, manifest


def load_data(manifest):
    train, validation = [], []
    for row in manifest["samples"]:
        image_path, skin_path = local_path(DATA, row["target"]), local_path(DATA, row["skin"])
        assert digest(image_path) == row["target_sha256"] and digest(skin_path) == row["skin_sha256"]
        image = read_rgb(image_path)
        skin = np.asarray(Image.open(skin_path)) > 0
        if row["split"] == "train":
            train.append((image, skin))
        else:
            for case in row["cases"]:
                path = local_path(DATA, case["mask"])
                assert digest(path) == case["mask_sha256"]
                holes = np.asarray(Image.open(path)) > 0
                assert not np.any(holes & ~skin)
                validation.append((row["id"], case["radius"], image, holes))
    return train, validation


def tensors(target, holes, device):
    image = torch.from_numpy(np.ascontiguousarray(target.transpose(2, 0, 1))).float()[None].to(device) / 255
    mask = torch.from_numpy(holes.astype(np.float32))[None, None].to(device)
    return image, mask


def evaluate(model, validation, device):
    model.eval()
    rows = []
    with torch.inference_mode():
        for identifier, radius, target, holes in validation:
            image, mask = tensors(target, holes, device)
            restored = model(image, mask).clamp(0, 1).mul(255).round()
            difference = (restored - image.mul(255).round()).abs()
            mae = float((difference * mask).sum().div(3 * mask.sum()))
            outside = float((difference * (1 - mask)).max())
            assert outside == 0
            rows.append({"id": identifier, "radius": radius, "missing_mae_rgb8": mae, "outside_max_rgb8": outside})
    model.train()
    return {"mean_missing_mae_rgb8": float(np.mean([row["missing_mae_rgb8"] for row in rows])), "rows": rows}


def train(resume=None):
    plan, manifest = checked_plan()
    if not torch.cuda.is_available():
        raise RuntimeError("Frozen plan requires CUDA training.")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(plan["threads"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(plan["seed"])
    torch.cuda.manual_seed_all(plan["seed"])
    rng = np.random.default_rng(plan["seed"])
    model = LocalRepairNet().to(plan["device"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=plan["lr"], weight_decay=plan["weight_decay"])
    train_rows, validation = load_data(manifest)
    report_path = OUTPUT / "report.json"
    report = {"plan_sha256": digest(PLAN), "completed": False, "history": [], "parameter_count": sum(p.numel() for p in model.parameters()),
              "professional_quality_verified": False, "reserved_test_images_opened": False, "production_enabled": False,
              "device": torch.cuda.get_device_name(), "precision": "float32", "limitations": plan["limitations"]}
    first_step, elapsed_before = 0, 0.
    if resume is None:
        OUTPUT.mkdir(parents=True, exist_ok=False)
    else:
        resume = resume.resolve()
        assert resume.parent == OUTPUT.resolve()
        state = torch.load(resume, map_location="cpu", weights_only=True)
        assert state["plan_sha256"] == digest(PLAN)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert not report["completed"] and state["step"] == report["history"][-1]["step"]
        assert digest(resume) == report["history"][-1]["checkpoint_sha256"]
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        first_step, elapsed_before = state["step"], report["history"][-1]["elapsed_seconds"]
    started = time.perf_counter()

    def checkpoint(step, loss=None):
        score = evaluate(model, validation, plan["device"])
        path = OUTPUT / f"checkpoint-{step:06d}.pt"
        if path.exists():
            raise ValueError("Refusing to overwrite an existing checkpoint.")
        save_checkpoint(path, {"plan_sha256": digest(PLAN), "step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                               "numpy_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()})
        report["history"].append({"step": step, "last_loss": loss, "validation": score,
                                  "elapsed_seconds": elapsed_before + time.perf_counter() - started,
                                  "checkpoint": path.name, "checkpoint_sha256": digest(path)})
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({"step": step, "loss": loss, "validation_mae_rgb8": score["mean_missing_mae_rgb8"],
                          "elapsed_seconds": report["history"][-1]["elapsed_seconds"]}), flush=True)

    if resume is None:
        checkpoint(0)
    for step in range(first_step + 1, plan["steps"] + 1):
        samples = [sample_patch(*train_rows[int(rng.integers(len(train_rows)))], rng, plan["crop"]) for _ in range(plan["batch"])]
        images = torch.from_numpy(np.stack([row[0].transpose(2, 0, 1) for row in samples])).float().to(plan["device"]) / 255
        holes = torch.from_numpy(np.stack([row[1] for row in samples])[:, None].astype(np.float32)).to(plan["device"])
        optimizer.zero_grad(set_to_none=True)
        restored = model(images, holes)
        loss = repair_loss(restored, images, holes, plan["gradient_weight"])
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss; retain existing checkpoints.")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), plan["gradient_clip"], error_if_nonfinite=True)
        if not torch.isfinite(norm):
            raise RuntimeError("Non-finite gradient.")
        optimizer.step()
        if step % plan["checkpoint_interval"] == 0 or step == plan["steps"]:
            checkpoint(step, float(loss.detach()))
    best = min(report["history"], key=lambda row: row["validation"]["mean_missing_mae_rgb8"])
    report.update(completed=True, best_step=best["step"], best_checkpoint=best["checkpoint"], best_checkpoint_sha256=best["checkpoint_sha256"],
                  elapsed_seconds=elapsed_before + time.perf_counter() - started)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"completed": True, "best_step": best["step"], "best_validation_mae": best["validation"]["mean_missing_mae_rgb8"],
                      "report_sha256": digest(report_path)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    prepare() if args.action == "prepare" else train(args.resume)
