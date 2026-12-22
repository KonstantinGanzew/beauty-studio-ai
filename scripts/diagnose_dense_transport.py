"""Frozen donor-search expansion: actual CPU/DirectML ranker and reference-assisted limits."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from beautystudio.model_store import ROOT, digest
from scripts.diagnose_repair_transport import OUTPUT as BASE_DIAGNOSTIC
from scripts.diagnose_transport_composition import checked as parent_checked, corrected_groups, radius_groups
from scripts.evaluate_focused_transport import SUMMARY as FOCUS_SUMMARY, OUTPUT as FOCUS_OUTPUT
from scripts.evaluate_local_repair import cases
from scripts.evaluate_repair_texture import flat_cases
from training.data import local_path, read_rgb
from training.dense_transport import candidates, diagnostic_labels, DENSE_OFFSETS
from training.local_repair import observations
from training.repair_transport import compose, boundary_observations
from training.train_local_repair import DATA
from training.transport_focus_candidate import TransportFocusCandidate

PLAN = ROOT / "data/examples/native-dense-transport-plan-v1.json"
OUTPUT = ROOT / ".artifacts/native-dense-transport-v1"
SUMMARY = ROOT / "docs/results/dense-transport-v1.json"
MODEL = ROOT / "runs/native-transport-focus-v1/focused/onnx-005500"


def prepare():
    prior, _ = parent_checked()
    focus = json.loads(FOCUS_SUMMARY.read_text(encoding="utf-8"))
    selection = next(row for row in focus["selections"] if row["variant"] == "focused")
    assert digest(MODEL / "model.onnx") == selection["onnx_sha256"]
    plan = {"protocol": "native-dense-transport-v1", "cases": 192, "subjects": 32,
            "offsets_xy": DENSE_OFFSETS, "legacy_prefix_count": 24,
            "search": "All nonzero translations on a 6-pixel grid within +/-48 in each axis. Original displacements first. No resizing or rotations.",
            "composition": "Same observed-only skin validity, bounded median RGB correction and classical Dirichlet solve as 0.41. Not a new AI model.",
            "model": selection["name"], "onnx_sha256": digest(MODEL / "model.onnx"), "card_sha256": digest(MODEL / "model.json"),
            "focus_summary_sha256": digest(FOCUS_SUMMARY), "gates": prior["gates"], "extra_gate": prior["extra_gate"],
            "modes": ["boundary", "neural-frozen", "target-cost", "target-texture-constrained"],
            "reference_assisted_modes": ["target-cost", "target-texture-constrained"],
            "runtime_score_max_abs": .001, "runtime_chunk": 96,
            "flat_controls": prior["flat_controls"], "parent_plan_sha256": prior["parent_plan_sha256"],
            "code_sha256": {name: digest(ROOT / name) for name in ("training/dense_transport.py", "scripts/diagnose_dense_transport.py", "training/transport_focus_candidate.py", "training/transport_candidate.py")},
            "limitations": ["Same development cohort used for earlier model selection; not an independent final test.",
                            "Frozen ranker was trained with the sparse donor set. This evaluates inference distribution shift, not a retrained dense model.",
                            "Reference-assisted selection sees hidden RGB and is diagnostic only, never a deployable method.",
                            "Candidate count bounds neither arbitrary texture reconstruction nor professional retouch quality.",
                            "Original pixels are reconstruction targets, not professional beauty after images."],
            "production_enabled": False, "professional_quality_verified": False}
    with PLAN.open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN), "displacements": len(DENSE_OFFSETS)}))


def checked():
    prior, manifest = parent_checked()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    assert plan["parent_plan_sha256"] == prior["parent_plan_sha256"]
    assert digest(FOCUS_SUMMARY) == plan["focus_summary_sha256"]
    assert digest(MODEL / "model.onnx") == plan["onnx_sha256"] and digest(MODEL / "model.json") == plan["card_sha256"]
    for path, checksum in plan["code_sha256"].items():
        assert digest(ROOT / path) == checksum
    return plan, manifest


def predict(engine, inputs, chunk):
    return np.concatenate([engine.predict(inputs[i:i + chunk]) for i in range(0, len(inputs), chunk)])


def run():
    plan, manifest = checked()
    OUTPUT.mkdir(exist_ok=False)
    focus = json.loads(FOCUS_SUMMARY.read_text(encoding="utf-8"))
    selected = next(row for row in focus["selections"] if row["variant"] == "focused")
    parent = next(row for row in selected["runtime"] if row["name"] == "onnx-dml")
    parent_rows = {(row["id"], row["radius"]): row for row in parent["rows"]}
    baseline = json.loads((BASE_DIAGNOSTIC / "report.json").read_text(encoding="utf-8"))["baseline_radii"]
    cpu = TransportFocusCandidate(MODEL, "cpu")
    gpu = TransportFocusCandidate(MODEL, "dml", profile_prefix=OUTPUT / "profile")
    assert gpu.device == "dml"
    report = {"completed": False, "plan_sha256": digest(PLAN), "cases": [], "rows": [], "flat_controls": [],
              "cpu_dml_score_max_abs": 0., "cpu_dml_choice_differences": 0, "legacy_choice_differences": 0,
              "legacy_images_exact": 0, "legacy_components_exact": 0, "candidate_count": 0, "legacy_candidate_count": 0,
              "production_enabled": False, "professional_quality_verified": False, "reserved_test_images_opened": False}
    started = time.monotonic()
    try:
        for index, (row, case, source, holes) in enumerate(cases(manifest)):
            skin_path = local_path(DATA, row["skin"])
            assert digest(skin_path) == row["skin_sha256"]
            skin = np.asarray(Image.open(skin_path)) > 0
            old, groups = corrected_groups(source, holes, skin), candidates(source, holes, skin)
            assert len(old) == len(groups) == 3
            components = []
            choices = {mode: [] for mode in plan["modes"]}
            legacy_choices = []
            for legacy, group in zip(old, groups):
                n = len(legacy.donors)
                assert group.offsets_xy[:n] == legacy.offsets_xy
                assert np.array_equal(group.inputs[:n], legacy.inputs) and np.array_equal(group.donors[:n], legacy.donors)
                report["legacy_components_exact"] += 1
                report["legacy_candidate_count"] += n
                report["candidate_count"] += len(group.donors)
                costs, ratios, feasible = diagnostic_labels(source, group)
                cpu_scores = predict(cpu, group.inputs, plan["runtime_chunk"])
                gpu_scores = predict(gpu, group.inputs, plan["runtime_chunk"])
                report["cpu_dml_score_max_abs"] = max(report["cpu_dml_score_max_abs"], float(np.abs(cpu_scores - gpu_scores).max()))
                report["cpu_dml_choice_differences"] += int(cpu_scores.argmax() != gpu_scores.argmax())
                assert report["cpu_dml_score_max_abs"] < plan["runtime_score_max_abs"] and report["cpu_dml_choice_differences"] == 0
                assert gpu.device == "dml" and gpu.fallback is None
                choices["boundary"].append(int(group.boundary_scores.argmin()))
                choices["neural-frozen"].append(int(gpu_scores.argmax()))
                choices["target-cost"].append(int(costs.argmin()))
                choices["target-texture-constrained"].append(min(feasible, key=lambda i: costs[i]) if feasible else int(costs.argmin()))
                legacy_choices.append(int(gpu_scores[:n].argmax()))
                components.append({"origin_xy": list(group.origin_xy), "offsets_xy": group.offsets_xy, "legacy_candidates": n,
                                   "boundary_scores": group.boundary_scores.tolist(), "target_costs": costs.tolist(), "gradient_energy_ratios": ratios,
                                   "feasible_candidates": feasible, "cpu_scores": cpu_scores.tolist(), "dml_scores": gpu_scores.tolist()})
            prior = parent_rows[(row["id"], case["radius"])]
            report["legacy_choice_differences"] += sum(a != b for a, b in zip(prior["choices"], legacy_choices))
            assert report["legacy_choice_differences"] == 0
            old_path = FOCUS_OUTPUT / selected["name"] / "onnx-dml" / row["id"] / f'{case["radius"]}.png'
            assert digest(old_path) == prior["result_sha256"]
            assert np.array_equal(compose(source, groups, legacy_choices), read_rgb(old_path))
            report["legacy_images_exact"] += 1
            report["cases"].append({"id": row["id"], "subject_id": row["subject_id"], "radius": case["radius"], "components": components})
            for mode, picked in choices.items():
                result = compose(source, groups, picked)
                measured = {**observations(source, result, holes), **boundary_observations(source, result, holes)}
                assert measured["outside_max_rgb8"] == 0
                path = OUTPUT / mode / row["id"] / f'{case["radius"]}.png'
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(result).save(path)
                report["rows"].append({"id": row["id"], "radius": case["radius"], "mode": mode, "choices": picked,
                                       "uses_hidden_targets": mode in plan["reference_assisted_modes"], "metrics": measured, "result_sha256": digest(path)})
            if (index + 1) % 12 == 0:
                print(json.dumps({"cases": index + 1, "candidates": report["candidate_count"], "elapsed_seconds": time.monotonic() - started}), flush=True)
            if (index + 1) % 48 == 0:
                (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        for identifier, colour, radius, source, holes in flat_cases(plan["flat_controls"]):
            groups = candidates(source, holes, np.ones(holes.shape, bool))
            chosen = []
            for group in groups:
                assert np.all(group.donors[:, group.support] == np.asarray(colour, np.uint8))
                chosen.append(int(predict(gpu, group.inputs, plan["runtime_chunk"]).argmax()))
            assert np.array_equal(compose(source, groups, chosen), source)
            report["flat_controls"].append({"id": identifier, "radius": radius, "colour": colour, "exact_candidates": sum(len(g.donors) for g in groups)})
        assert gpu.device == "dml" and gpu.fallback is None
        probe = groups[0].inputs
        reference = predict(cpu, probe, plan["runtime_chunk"])
        repeated = predict(gpu, probe, plan["runtime_chunk"])
        assert np.array_equal(repeated, predict(gpu, probe, plan["runtime_chunk"]))
        original_run = gpu._run
        def fail(_):
            gpu._run = original_run
            raise RuntimeError("Controlled dense-search GPU failure")
        gpu._run = fail
        recovered = predict(gpu, probe, plan["runtime_chunk"])
        assert gpu.device == "cpu" and gpu.fallback == "RuntimeError" and np.array_equal(reference, recovered)
        report["fresh_cpu_recovery_exact"] = True
        report["gpu_repeat_exact"] = True
        gpu.close()
        providers = Counter()
        for path in gpu.profile_paths:
            events = json.loads(Path(path).read_text(encoding="utf-8"))
            providers.update(event["args"]["provider"] for event in events if event.get("args", {}).get("provider") and event.get("name", "").endswith("_kernel_time"))
        assert providers["DmlExecutionProvider"] > 0
        report["profiles"] = [{"path": path, "sha256": digest(Path(path))} for path in gpu.profile_paths]
        report["provider_kernel_events"] = dict(providers)
        report["variants"] = []
        for mode in plan["modes"]:
            rows = [row for row in report["rows"] if row["mode"] == mode]
            radii = radius_groups(rows, baseline, plan["gates"])
            report["variants"].append({"mode": mode, "radii": radii, "all_radius_gates_passed": all(row["passed"] for row in radii.values()),
                                       "mean_missing_mae_rgb8": float(np.mean([row["metrics"]["missing_mae_rgb8"] for row in rows]))})
        report["no_texture_feasible_components"] = sum(not c["feasible_candidates"] for case in report["cases"] for c in case["components"])
        report["elapsed_seconds"] = time.monotonic() - started
        report["completed"] = True
    except Exception as error:
        report["failure"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        cpu.close()
        gpu.close()
        (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {k: v for k, v in report.items() if k != "cases"}
    summary["report_sha256"] = digest(OUTPUT / "report.json")
    summary["case_counts"] = [{"id": c["id"], "radius": c["radius"], "candidates_per_component": [len(g["offsets_xy"]) for g in c["components"]]} for c in report["cases"]]
    with SUMMARY.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps({"completed": True, "variants": report["variants"], "candidates": report["candidate_count"], "no_texture_feasible_components": report["no_texture_feasible_components"], "runtime_max_abs": report["cpu_dml_score_max_abs"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    prepare() if parser.parse_args().action == "prepare" else run()
