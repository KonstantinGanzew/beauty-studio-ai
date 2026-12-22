"""Train original donor ranking from visible features and separate reconstruction labels."""
import argparse
import hashlib
import json
import os
import time

import numpy as np
from PIL import Image
import torch

from beautystudio.model_store import ROOT, digest
from scripts.diagnose_repair_transport import OUTPUT as DIRECT
from scripts.diagnose_transport_composition import OUTPUT as COMPOSED, radius_groups
from scripts.prepare_transport_training import OUTPUT as CACHE, PLAN as DATA_PLAN, checked as checked_data
from training.data import local_path, read_rgb
from training.local_repair import observations
from training.repair_transport import boundary_observations
from training.train import save_checkpoint
from training.train_local_repair import DATA
from training.transport_ranker import ARCHITECTURE, DonorRanker, ranking_loss

PLAN = ROOT / "data/examples/native-transport-ranking-training-plan-v1.json"
OUTPUT = ROOT / "runs/native-transport-ranking-v1"


def prepare():
    checked_data()
    parent = json.loads((ROOT / "data/examples/native-transport-composition-plan-v1.json").read_text(encoding="utf-8"))
    plan = {"protocol": "native-transport-ranking-training-v1", "architecture": ARCHITECTURE,
            "data_plan_sha256": digest(DATA_PLAN), "data_manifest_sha256": digest(CACHE / "manifest.json"),
            "seed": 20261223, "steps": 6000, "checkpoint_interval": 500, "batch_groups": 16,
            "lr": .0003, "weight_decay": .0001, "gradient_clip": 1., "temperature_rgb8": 1., "threads": 2,
            "augmentation": "Per-group random horizontal reflection and 0/90/180/270 rotation, shared across every candidate; native pixels only.",
            "optimizer": "AdamW", "loss": "Equal group-weight soft-label cross entropy; target probability softmax(-RGB8 reconstruction cost / 1).",
            "selection": "Retain all checkpoints; minimum validation masked RGB8 MAE. Also record minimum MAE checkpoint passing all prior radius and boundary gates, if any.",
            "gates": parent["gates"], "code_sha256": {name: digest(ROOT / name) for name in (
                "training/train_transport_ranker.py", "training/transport_ranker.py")},
            "parameter_count": sum(value.numel() for value in DonorRanker().parameters()),
            "limitations": parent["limitations"], "production_enabled": False, "professional_quality_verified": False}
    with PLAN.open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN), "parameters": plan["parameter_count"]}))


def checked():
    checked_data()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    assert digest(DATA_PLAN) == plan["data_plan_sha256"] and digest(CACHE / "manifest.json") == plan["data_manifest_sha256"]
    for path, checksum in plan["code_sha256"].items():
        assert digest(ROOT / path) == checksum
    manifest = json.loads((CACHE / "manifest.json").read_text(encoding="utf-8"))
    for name in ("inputs", "costs"):
        path = CACHE / ("inputs.bin" if name == "inputs" else "costs.npy")
        assert digest(path) == manifest[name + "_sha256"]
    return plan, manifest


def load_cache(manifest):
    data = np.memmap(CACHE / "inputs.bin", mode="r", dtype=np.uint8, shape=tuple(manifest["inputs_shape"]))
    labels = np.load(CACHE / "costs.npy", mmap_mode="r", allow_pickle=False)
    assert len(labels) == len(data)
    validation, originals = [], {}
    for case in manifest["validation_cases"]:
        if case["id"] not in originals:
            path = local_path(DATA, case["target"])
            assert digest(path) == case["target_sha256"]
            originals[case["id"]] = read_rgb(path)
        path = local_path(DATA, case["mask"])
        assert digest(path) == case["mask_sha256"]
        validation.append((case, originals[case["id"]], np.asarray(Image.open(path)) > 0))
    return data, labels, validation


def reconstruct(source, group_indices, choices, groups, data):
    result = source.copy()
    for index in group_indices:
        group = groups[index]
        candidate = data[group["start"] + choices[index]]
        rgb = candidate[3:6].transpose(1, 2, 0)
        support = candidate[6] > 0
        x, y = group["origin_xy"]
        result[y:y + 48, x:x + 48][support] = rgb[support]
    return result


def choices_and_scores(model, manifest, data, device="cuda"):
    indices = [i for i, group in enumerate(manifest["groups"]) if group["split"] == "val"]
    choices, scores = {}, {}
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(indices), 16):
            selected = indices[start:start + 16]
            inputs = np.concatenate([data[manifest["groups"][i]["start"]:manifest["groups"][i]["start"] + manifest["groups"][i]["count"]] for i in selected])
            values = model(torch.from_numpy(inputs).to(device=device, dtype=torch.float32) / 255).cpu().numpy()
            cursor = 0
            for index in selected:
                count = manifest["groups"][index]["count"]
                group_scores = values[cursor:cursor + count]
                assert np.isfinite(group_scores).all()
                choices[index] = int(group_scores.argmax())
                scores[index] = group_scores.tolist()
                cursor += count
    return choices, scores


def measure(choices, manifest, data, labels, validation, baseline, gates):
    rows = []
    for case, source, holes in validation:
        result = reconstruct(source, case["group_indices"], choices, manifest["groups"], data)
        metrics = {**observations(source, result, holes), **boundary_observations(source, result, holes)}
        assert metrics["outside_max_rgb8"] == 0
        rows.append({"id": case["id"], "radius": case["radius"], "choices": [choices[i] for i in case["group_indices"]], "metrics": metrics})
    regrets, oracle_agreement = [], []
    for index, choice in choices.items():
        group = manifest["groups"][index]
        cost = labels[group["start"]:group["start"] + group["count"]]
        regrets.append(float(cost[choice] - cost.min()))
        oracle_agreement.append(choice == int(cost.argmin()))
    groups = radius_groups(rows, baseline, gates)
    return {"rows": rows, "radii": groups, "mean_missing_mae_rgb8": float(np.mean([row["metrics"]["missing_mae_rgb8"] for row in rows])),
            "mean_component_cost_regret_rgb8": float(np.mean(regrets)), "oracle_candidate_agreement": float(np.mean(oracle_agreement)),
            "all_radius_gates_passed": all(row["passed"] for row in groups.values())}


def run():
    plan, manifest = checked()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(plan["threads"])
    torch.manual_seed(plan["seed"])
    torch.cuda.manual_seed_all(plan["seed"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    rng = np.random.default_rng(plan["seed"])
    data, labels, validation = load_cache(manifest)
    baseline = json.loads((DIRECT / "report.json").read_text(encoding="utf-8"))["baseline_radii"]
    original_boundary = {(row["id"], row["radius"]): row for row in json.loads((COMPOSED / "report.json").read_text(encoding="utf-8"))["rows"] if row["mode"] == "boundary"}
    boundary_choices = {i: group["boundary_choice"] for i, group in enumerate(manifest["groups"]) if group["split"] == "val"}
    boundary_scores = measure(boundary_choices, manifest, data, labels, validation, baseline, plan["gates"])
    for row in boundary_scores["rows"]:
        assert row["metrics"] == original_boundary[(row["id"], row["radius"])]["metrics"]
    model = DonorRanker().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=plan["lr"], weight_decay=plan["weight_decay"])
    train_indices = [i for i, group in enumerate(manifest["groups"]) if group["split"] == "train"]
    OUTPUT.mkdir(exist_ok=False)
    report = {"plan_sha256": digest(PLAN), "completed": False, "history": [], "boundary_control": boundary_scores,
              "device": torch.cuda.get_device_name(), "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
              "production_enabled": False, "professional_quality_verified": False, "reserved_test_images_opened": False}
    sequence = hashlib.sha256()
    start = time.perf_counter()

    def checkpoint(step, loss=None):
        choices, _ = choices_and_scores(model, manifest, data)
        values = measure(choices, manifest, data, labels, validation, baseline, plan["gates"])
        path = OUTPUT / f"checkpoint-{step:06d}.pt"
        save_checkpoint(path, {"plan_sha256": digest(PLAN), "architecture": ARCHITECTURE, "step": step,
                               "model": model.state_dict(), "optimizer": optimizer.state_dict(), "numpy_rng": rng.bit_generator.state,
                               "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()})
        report["history"].append({"step": step, "last_loss": loss, "validation": values, "checkpoint": path.name,
                                  "checkpoint_sha256": digest(path), "elapsed_seconds": time.perf_counter() - start})
        (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({"step": step, "mae_rgb8": values["mean_missing_mae_rgb8"], "regret_rgb8": values["mean_component_cost_regret_rgb8"],
                          "passed": values["all_radius_gates_passed"], "seconds": time.perf_counter() - start}), flush=True)
        model.train()

    checkpoint(0)
    for step in range(1, plan["steps"] + 1):
        batch, costs, lengths = [], [], []
        for _ in range(plan["batch_groups"]):
            index = train_indices[int(rng.integers(len(train_indices)))]
            group = manifest["groups"][index]
            inputs = data[group["start"]:group["start"] + group["count"]]
            flip, turns = bool(rng.integers(2)), int(rng.integers(4))
            sequence.update(np.asarray([index, flip, turns], dtype="<i8").tobytes())
            if flip:
                inputs = inputs[:, :, :, ::-1]
            batch.append(np.rot90(inputs, turns, axes=(2, 3)))
            costs.append(labels[group["start"]:group["start"] + group["count"]])
            lengths.append(group["count"])
        inputs = torch.from_numpy(np.concatenate(batch)).float().cuda() / 255
        targets = torch.from_numpy(np.concatenate(costs)).float().cuda()
        optimizer.zero_grad(set_to_none=True)
        loss = ranking_loss(model(inputs), targets, lengths, plan["temperature_rgb8"])
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite ranking loss; earlier checkpoints are retained.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), plan["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
        if step % plan["checkpoint_interval"] == 0:
            checkpoint(step, float(loss.detach()))
    best = min(report["history"], key=lambda row: row["validation"]["mean_missing_mae_rgb8"])
    eligible = [row for row in report["history"] if row["validation"]["all_radius_gates_passed"]]
    quality = min(eligible, key=lambda row: row["validation"]["mean_missing_mae_rgb8"]) if eligible else None
    report.update(completed=True, best_step=best["step"], best_checkpoint=best["checkpoint"], best_checkpoint_sha256=best["checkpoint_sha256"],
                  quality_selected_step=quality["step"] if quality else None, training_sequence_sha256=sequence.hexdigest(), elapsed_seconds=time.perf_counter() - start)
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"completed": True, "best_step": best["step"], "quality_step": report["quality_selected_step"], "report_sha256": digest(OUTPUT / "report.json")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    prepare() if parser.parse_args().action == "prepare" else run()
