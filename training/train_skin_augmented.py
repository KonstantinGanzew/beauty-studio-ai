"""Bounded full-batch SCIN decoder experiment with true input augmentation."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from beautystudio.model_store import ROOT, digest
from .blemish_candidate import FILES, load_detector
from .partial_skin import load
from .skin_augmentation import VIEWS, transform
from .skin_transfer import DecoderTail, capture_input, frozen_digest, normalized
from .train_partial_skin import balanced_loss, metrics, pilot_gates


def train(plan_path, output, *, partial_research=False, allow_drafts=False):
    if not partial_research or not allow_drafts:
        raise ValueError("Explicit --partial-research --allow-drafts required for this bounded experiment.")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan["protocol"] != "scin-input-augmentation-v1" or tuple(plan["views"]) != VIEWS:
        raise ValueError("Unexpected augmentation protocol.")
    for name, checksum in plan["code_sha256"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError("Frozen experiment code changed: " + name)
    manifest_path = ROOT / plan["manifest"]
    if digest(manifest_path) != plan["manifest_sha256"]:
        raise ValueError("Frozen dataset changed.")
    control_path = ROOT / plan["control_report"]
    if digest(control_path) != plan["control_report_sha256"]:
        raise ValueError("Frozen unaugmented control report changed.")
    control = json.loads(control_path.read_text(encoding="utf-8"))
    for name, checksum in control["code_sha256"].items():
        if digest(ROOT / name) != checksum:
            raise ValueError("Control implementation changed.")
    for key in ("manifest_sha256", "learning_rate", "weight_decay", "steps", "evaluate_every", "seed", "gates", "threshold"):
        if plan[key] != control["plan"][key]:
            raise ValueError("Unmatched control setting: " + key)
    _, samples = load(manifest_path, allow_drafts=True)
    if sum(row["split"] == "train" for row, _, _ in samples) != 17 or len(samples) != 20:
        raise ValueError("Expected the frozen 17 training and 3 development crops.")
    if not torch.cuda.is_available():
        raise RuntimeError("This matched experiment requires CUDA; CPU evaluation is separate.")
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.manual_seed(plan["seed"])
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.reset_peak_memory_stats()
    model = load_detector(ROOT / plan["model_source"]).cuda().eval().requires_grad_(False)
    before = frozen_digest(model, ("dc_images_1.", "dc_images_2."))
    if before != control["backbone_before_sha256"]:
        raise ValueError("The control used a different frozen backbone.")
    tail = DecoderTail(model).cuda()
    if sum(p.numel() for p in tail.parameters()) != plan["trainable_parameters"]:
        raise ValueError("Trainable parameter count changed.")
    cache, initial_max, control_max = {}, 0., 0.
    transformed_records = []
    for split in ("train", "validation"):
        selected = [(row, rgb, labels) for row, rgb, labels in samples if row["split"] == split]
        names = VIEWS if split == "train" else ("identity",)
        group = {}
        for index, (row, rgb, labels) in enumerate(selected):
            if rgb.shape != (384, 384, 3):
                raise ValueError("Expected native 384x384 RGB8.")
            for view_index, name in enumerate(names):
                pixels, marks = transform(rgb, labels, name)
                if any(np.sum(marks == value) != np.sum(labels == value) for value in (0, 1, 255)):
                    raise ValueError("Augmentation changed label counts.")
                image = normalized(pixels, "cuda")
                feature, baseline = capture_input(model, image, "dc_images_2")
                target = torch.from_numpy(marks.copy())[None, None].cuda()
                if not group:
                    for key, tensor in (("features", feature), ("images", image), ("labels", target)):
                        group[key] = torch.empty((len(names), len(selected), *tensor.shape[1:]), dtype=tensor.dtype, device="cuda")
                group["features"][view_index, index].copy_(feature[0])
                group["images"][view_index, index].copy_(image[0])
                group["labels"][view_index, index].copy_(target[0])
                with torch.no_grad():
                    initial_max = max(initial_max, float((tail(feature, image) - baseline).abs().max()))
                if name == "identity":
                    probability = baseline.sigmoid().squeeze().cpu().numpy()
                    name_baseline = row["id"] + "-baseline.npy"
                    old_file = control_path.parent / name_baseline
                    if digest(old_file) != control["files_sha256"][name_baseline]:
                        raise ValueError("Saved control baseline changed.")
                    control_max = max(control_max, float(np.max(np.abs(probability - np.load(old_file, allow_pickle=False)))))
                    np.save(output / name_baseline, probability)
                transformed_records.append({"id": row["id"], "split": split, "view": name,
                                            "candidate_pixels": int((marks == 1).sum()), "retained_pixels": int((marks == 0).sum()),
                                            "unknown_pixels": int((marks == 255).sum())})
            print(json.dumps({"cached_case": row["id"], "split": split, "views": len(names)}), flush=True)
        cache[split] = group
    if initial_max > 1e-6 or control_max > 1e-6:
        raise ValueError("Baseline reproduction tolerance failed before training.")
    cache_seconds = time.monotonic() - started
    optimizer = torch.optim.AdamW(tail.parameters(), lr=plan["learning_rate"], weight_decay=plan["weight_decay"])
    rng = np.random.default_rng(plan["seed"])
    # One independently drawn view for every training case at every step.
    schedule = rng.integers(0, len(VIEWS), size=(plan["steps"], 17), dtype=np.int64)
    np.save(output / "view-schedule.npy", schedule)
    positions = torch.arange(17, device="cuda")
    history, best, best_step, best_loss = [], None, 0, float("inf")
    for step in range(plan["steps"] + 1):
        if step:
            choices = torch.from_numpy(schedule[step - 1]).cuda()
            data = cache["train"]
            optimizer.zero_grad(set_to_none=True)
            logits = tail(data["features"][choices, positions], data["images"][choices, positions])
            loss = balanced_loss(logits, data["labels"][choices, positions])
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss.")
            loss.backward()
            optimizer.step()
        if step % plan["evaluate_every"] == 0 or step == plan["steps"]:
            record = {"step": step}
            with torch.no_grad():
                for split, data in cache.items():
                    logits = tail(data["features"][0], data["images"][0])
                    record[split] = {"balanced_bce": float(balanced_loss(logits, data["labels"][0])),
                                     **metrics(logits.sigmoid().cpu().numpy(), data["labels"][0].cpu().numpy())}
            history.append(record)
            if record["validation"]["balanced_bce"] < best_loss:
                best_loss, best_step = record["validation"]["balanced_bce"], step
                best = {key: value.detach().cpu().clone() for key, value in tail.state_dict().items()}
            (output / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            print(json.dumps(record), flush=True)
    tail.load_state_dict(best, strict=True)
    tail.install(model)
    rows = []
    with torch.no_grad():
        for row, rgb, labels in samples:
            probability = model(normalized(rgb, "cuda")).sigmoid().squeeze().cpu().numpy()
            np.save(output / (row["id"] + "-selected.npy"), probability)
            baseline = np.load(output / (row["id"] + "-baseline.npy"), allow_pickle=False)
            rows.append({"id": row["id"], "split": row["split"], "baseline": metrics(baseline, labels),
                         "selected": metrics(probability, labels)})
    after = frozen_digest(model, ("dc_images_1.", "dc_images_2."))
    if before != after or any(module.training for module in model.modules()) or any(module.training for module in tail.modules()):
        raise ValueError("Frozen weights, BatchNorm statistics or evaluation mode changed.")
    selected_record = next(row for row in history if row["step"] == best_step)
    validation = [row["selected"] for row in rows if row["split"] == "validation"]
    actual = {"candidate_recall": sum(row["true_positive"] for row in validation) / sum(row["candidate_pixels"] for row in validation),
              "retained_false_positive_rate": sum(row["false_positive"] for row in validation) / sum(row["retained_pixels"] for row in validation)}
    gates = pilot_gates(history[0]["validation"], actual, validation, plan["gates"])
    torch.save({"architecture": "modelscope-native-spatial-decoder-v1", "tail": best,
                "base_checkpoint_sha256": FILES["joint_20210926.pth"][1], "plan_sha256": digest(plan_path),
                "selected_step": best_step}, output / "selected-tail.pt")
    report = {"completed": True, "protocol": plan["protocol"], "plan": plan, "plan_sha256": digest(plan_path),
              "manifest_sha256": digest(manifest_path), "device": "cuda", "torch": torch.__version__,
              "selected_step": best_step, "initial_cached_full_max_logit_difference": initial_max,
              "control_baseline_max_probability_difference": control_max,
              "backbone_before_sha256": before, "backbone_after_sha256": after,
              "transformed_records": transformed_records, "history": history, "selected": selected_record,
              "actual_validation": actual, "rows": rows, "pilot_gates": gates, "pilot_passed": all(gates.values()),
              "seconds": time.monotonic() - started, "cache_seconds": cache_seconds,
              "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
              "expert_verified": False, "independent_test": False, "production_enabled": False,
              "reserved_test_pixels_read_in_this_pilot": False,
              "code_sha256": plan["code_sha256"],
              "files_sha256": {path.name: digest(path) for path in output.iterdir() if path.is_file()}}
    with (output / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps({"completed": True, "selected_step": best_step, "actual_validation": actual,
                      "gates": gates, "seconds": report["seconds"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--partial-research", action="store_true")
    parser.add_argument("--allow-drafts", action="store_true")
    args = parser.parse_args()
    train(args.plan, args.output, partial_research=args.partial_research, allow_drafts=args.allow_drafts)
