"""Measure fit of frozen donor rankers on every train and development candidate."""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch

from beautystudio.model_store import ROOT, digest
from scripts.prepare_compact_donors import OUTPUT as COMPACT
from scripts.prepare_dense_training import OUTPUT as CACHE
from training.compact_donors import CompactDonors
from training.context_transport_ranker import from_state
from training.dense_ranking import sample_candidates
from training.ranking_diagnostics import aggregate, ranking_statistics
from training.train_context_ranker import checked as training_checked, PLAN as TRAIN_PLAN, OUTPUT as TRAINING, PARENT

PLAN = ROOT / "data/examples/native-ranking-fit-plan-v1.json"
OUTPUT = ROOT / ".artifacts/native-ranking-fit-v1"
SUMMARY = ROOT / "docs/results/ranking-fit-v1.json"


def prepare():
    _, manifest = training_checked(verify_cache=False)
    trained = json.loads((TRAINING / "report.json").read_text(encoding="utf-8"))
    assert trained["completed"]
    models = [{"name": "parent-13000", "checkpoint": str(PARENT.relative_to(ROOT)).replace("\\", "/"),
               "sha256": digest(PARENT), "reference_variant": "control", "reference_step": 0}]
    for variant in trained["variants"]:
        row = variant["history"][-1]
        assert row["step"] == 3000
        path = TRAINING / variant["name"] / row["checkpoint"]
        models.append({"name": variant["name"] + "-16000", "checkpoint": str(path.relative_to(ROOT)).replace("\\", "/"),
                       "sha256": digest(path), "reference_variant": variant["name"], "reference_step": 3000})
    result = {"protocol": "native-ranking-fit-v1", "training_plan_sha256": digest(TRAIN_PLAN),
              "training_report_sha256": digest(TRAINING / "report.json"), "data_manifest_sha256": digest(CACHE / "manifest.json"),
              "models": models, "groups": len(manifest["groups"]), "candidates": manifest["inputs_shape"][0],
              "precision": "FP32; deterministic; TF32 disabled", "batch_candidates": 384, "threads": 2,
              "subset_seed": 20261223, "subset_candidates": 32,
              "full_metrics": "Equal-component soft-target KL and cross entropy at temperature 1, cost regret, top-1/top-5 quality, expected costs, entropy, texture feasibility and score/cost correlation. Separately report train/validation and each radius.",
              "subset_diagnostic": "One fixed target-assisted subset per group, using the previous training sampler and reusing full-set logits. Includes true minimum-cost and minimum-cost texture-feasible candidates. This artificial offline measurement is NOT an inference method or an independent validation result, including when applied to validation groups.",
              "checkpoint_rule": "Parent and final trained states only, chosen before this diagnostic. Do not select or promote a model from these diagnostic results.",
              "visual_rule": "Final context model: highest training cost regret at each radius, plus the previously observed validation bright insertion. Reference-assisted oracle is labeled nondeployable.",
              "code_sha256": {name: digest(ROOT / name) for name in ("training/ranking_diagnostics.py", "scripts/diagnose_ranking_fit.py")},
              "reserved_test_images_opened": False, "production_enabled": False, "professional_quality_verified": False}
    with PLAN.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN), "models": [row["name"] for row in models]}), flush=True)


def checked():
    _, manifest = training_checked(verify_cache=False)
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    assert digest(TRAIN_PLAN) == plan["training_plan_sha256"] and digest(TRAINING / "report.json") == plan["training_report_sha256"]
    assert digest(CACHE / "manifest.json") == plan["data_manifest_sha256"]
    for name, checksum in plan["code_sha256"].items():
        assert digest(ROOT / name) == checksum
    for model in plan["models"]:
        assert digest(ROOT / model["checkpoint"]) == model["sha256"]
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
    data = CompactDonors(COMPACT)
    costs = np.load(CACHE / "costs.npy", allow_pickle=False)
    feasible = np.load(CACHE / "texture.npy", allow_pickle=False)
    trained = json.loads((TRAINING / "report.json").read_text(encoding="utf-8"))
    rng, subsets = np.random.default_rng(plan["subset_seed"]), []
    sequence = hashlib.sha256()
    for index, group in enumerate(manifest["groups"]):
        a, b = group["start"], group["start"] + group["count"]
        selected = sample_candidates(costs[a:b], feasible[a:b], rng, plan["subset_candidates"])
        subsets.append(selected)
        sequence.update(np.asarray([index, len(selected), *selected], dtype="<i8").tobytes())
    OUTPUT.mkdir(exist_ok=False)
    report = {"completed": False, "plan_sha256": digest(PLAN), "subset_sequence_sha256": sequence.hexdigest(),
              "models": [], "reserved_test_images_opened": False, "production_enabled": False, "professional_quality_verified": False}
    try:
        for selected in plan["models"]:
            started = time.monotonic()
            state = torch.load(ROOT / selected["checkpoint"], map_location="cpu", weights_only=True)
            model = from_state(state).cuda().eval()
            scores = np.empty(len(data), np.float32)
            # Keep validation batch boundaries identical to the frozen trainer.
            for split in ("train", "val"):
                groups = [g for g in manifest["groups"] if g["split"] == split]
                start, stop = groups[0]["start"], groups[-1]["start"] + groups[-1]["count"]
                assert sum(g["count"] for g in groups) == stop - start
                with torch.inference_mode():
                    for a in range(start, stop, plan["batch_candidates"]):
                        b = min(a + plan["batch_candidates"], stop)
                        inputs = torch.from_numpy(data[a:b]).to(device="cuda", dtype=torch.float32) / 255
                        scores[a:b] = model(inputs).cpu().numpy()
                print(json.dumps({"model": selected["name"], "scored_split": split, "candidates": stop - start, "seconds": time.monotonic() - started}), flush=True)
            assert np.isfinite(scores).all()
            path = OUTPUT / (selected["name"] + "-scores.npy")
            with path.open("xb") as stream:
                np.save(stream, scores, allow_pickle=False)
            rows, choices = [], {}
            for index, group in enumerate(manifest["groups"]):
                a, b = group["start"], group["start"] + group["count"]
                subset = subsets[index]
                full = ranking_statistics(scores[a:b], costs[a:b], feasible[a:b])
                sampled = ranking_statistics(scores[a:b][subset], costs[a:b][subset], feasible[a:b][subset])
                sampled["global_group_choice"] = int(subset[sampled["choice"]])
                choices[index] = full["choice"]
                rows.append({"index": index, "id": group["id"], "subject_id": group["subject_id"], "split": group["split"],
                             "radius": group["radius"], "full": full, "training_style_subset": sampled,
                             "boundary_cost_rgb8": float(costs[a + group["boundary_choice"]])})
            reference = next(row for variant in trained["variants"] if variant["name"] == selected["reference_variant"] for row in variant["history"] if row["step"] == selected["reference_step"])["validation"]
            for row, case in zip(reference["rows"], manifest["validation_cases"]):
                assert row["choices"] == [choices[i] for i in case["group_indices"]]
            summarized = {}
            for split in ("train", "val"):
                subset_rows = [row for row in rows if row["split"] == split]
                summarized[split] = {"full": aggregate(subset_rows, "full"), "training_style_subset": aggregate(subset_rows, "training_style_subset"),
                                     "mean_boundary_cost_rgb8": float(np.mean([row["boundary_cost_rgb8"] for row in subset_rows])),
                                     "radii": {str(radius): {field: aggregate([row for row in subset_rows if row["radius"] == radius], field) for field in ("full", "training_style_subset")}
                                               for radius in (3, 6, 12)}}
            assert abs(summarized["val"]["full"]["mean_cost_regret_rgb8"] - reference["mean_component_cost_regret_rgb8"]) < 1e-6
            metrics_path = OUTPUT / (selected["name"] + "-groups.json")
            with metrics_path.open("x", encoding="utf-8") as stream:
                json.dump(rows, stream, indent=2)
            result = {**selected, "architecture": state["architecture"], "scores_sha256": digest(path), "groups_sha256": digest(metrics_path),
                      "summary": summarized, "frozen_validation_choices_exact": True, "elapsed_seconds": time.monotonic() - started}
            report["models"].append(result)
            (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps({"model": selected["name"], "train": summarized["train"]["full"], "validation": summarized["val"]["full"]}), flush=True)
            model = state = None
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
