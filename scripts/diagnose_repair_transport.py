"""Frozen visible-donor coverage and target-assisted limits before ranker training."""
import argparse
import json

import numpy as np
from PIL import Image

from beautystudio.model_store import ROOT, digest
from scripts.evaluate_local_repair import BASELINE, aggregate, cases, checked_evaluation
from training.data import local_path, read_rgb
from training.local_repair import observations
from training.repair_transport import OFFSETS, SIDE, candidates, compose, target_costs, boundary_observations
from training.train_local_repair import DATA

PLAN = ROOT / "data/examples/native-repair-transport-diagnostic-plan-v1.json"
OUTPUT = ROOT / ".artifacts/native-repair-transport-diagnostic-v1"


def prepare():
    prior, _ = checked_evaluation()
    plan = {"protocol": "native-repair-transport-diagnostic-v1", "cases": 192, "subjects": 32, "window": SIDE,
            "offsets_xy": OFFSETS, "correction": "Per-channel median RGB8 difference on a two-pixel observed skin ring, rounded and bounded to +/-12.",
            "donor_validity": "Entire dilated component must be observed source skin. No hidden RGB in donor patches, features or boundary score.",
            "modes": ["boundary", "target-cost", "target-texture-constrained"],
            "target_assisted_modes": ["target-cost", "target-texture-constrained"],
            "target_cost": "Missing RGB8 MAE plus 0.2 mean absolute gradient error including the boundary; training/diagnostic labels only.",
            "texture_constraint": [0.85, 1.15], "gates": prior["gates"],
            "extra_gate": "Boundary finite-difference error <= 1.05 LaMa, separately for each radius.",
            "code_sha256": {name: digest(ROOT / name) for name in ("training/repair_transport.py", "scripts/diagnose_repair_transport.py")},
            "prior_summary_sha256": digest(ROOT / "docs/results/native-repair-texture-v1.json"),
            "baseline_report_sha256": digest(BASELINE / "report.json"),
            "limitations": ["Previous development subjects; not fresh final test data.",
                            "Target-assisted selection reads hidden pixels and is not a deployable method.",
                            "Finite donor set does not bound arbitrary learned spatial transport.",
                            "Original pixels are reconstruction targets, not professional beauty retouch labels.",
                            "Donor copying may reproduce inappropriate marks; no semantic or professional qualification."],
            "production_enabled": False, "professional_quality_verified": False}
    with PLAN.open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN)}))


def checked():
    _, manifest = checked_evaluation()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    for path, checksum in plan["code_sha256"].items():
        assert digest(ROOT / path) == checksum
    assert digest(ROOT / "docs/results/native-repair-texture-v1.json") == plan["prior_summary_sha256"]
    assert digest(BASELINE / "report.json") == plan["baseline_report_sha256"]
    return plan, manifest


def run():
    plan, manifest = checked()
    OUTPUT.mkdir(exist_ok=False)
    report = {"plan_sha256": digest(PLAN), "completed": False, "rows": [], "unavailable": [], "baseline_rows": [],
              "production_enabled": False, "professional_quality_verified": False, "reserved_test_images_opened": False}
    baseline = json.loads((BASELINE / "report.json").read_text(encoding="utf-8"))
    baseline_rows = {(row["id"], row["radius"]): row for row in baseline["rows"]}
    for index, (row, case, source, holes) in enumerate(cases(manifest)):
        skin_path = local_path(DATA, row["skin"])
        assert digest(skin_path) == row["skin_sha256"]
        skin = np.asarray(Image.open(skin_path)) > 0
        radius = case["radius"]
        base_path = BASELINE / row["id"] / f"{radius}.png"
        assert digest(base_path) == baseline_rows[(row["id"], radius)]["result_sha256"]
        lama = read_rgb(base_path)
        report["baseline_rows"].append({"id": row["id"], "radius": radius,
                                         "metrics": {**observations(source, lama, holes), **boundary_observations(source, lama, holes)}})
        try:
            groups = candidates(source, holes, skin)
        except ValueError as error:
            report["unavailable"].append({"id": row["id"], "radius": radius, "reason": str(error)})
            continue
        choices = {mode: [] for mode in plan["modes"]}
        components = []
        for group in groups:
            costs = target_costs(source, group)
            x, y = group.origin_xy
            original = source[y:y + SIDE, x:x + SIDE]
            candidate_metrics = [observations(original, donor, group.support) for donor in group.donors]
            feasible = [i for i, metrics in enumerate(candidate_metrics)
                        if metrics["gradient_energy_ratio"] is not None and .85 <= metrics["gradient_energy_ratio"] <= 1.15]
            if candidate_metrics[0]["target_gradient_rgb8"] == 0:
                feasible = [i for i, metrics in enumerate(candidate_metrics) if metrics["result_gradient_rgb8"] == 0]
            choices["boundary"].append(int(group.boundary_scores.argmin()))
            choices["target-cost"].append(int(costs.argmin()))
            choices["target-texture-constrained"].append(min(feasible, key=lambda i: costs[i]) if feasible else int(costs.argmin()))
            components.append({"origin_xy": list(group.origin_xy), "pixels": int(group.support.sum()), "offsets_xy": group.offsets_xy,
                               "corrections_rgb8": group.corrections_rgb8, "boundary_scores": group.boundary_scores.tolist(),
                               "target_costs": costs.tolist(), "feasible_candidates": feasible,
                               "gradient_energy_ratios": [metrics["gradient_energy_ratio"] for metrics in candidate_metrics]})
        for mode, selected in choices.items():
            result = compose(source, groups, selected)
            metrics = {**observations(source, result, holes), **boundary_observations(source, result, holes)}
            assert metrics["outside_max_rgb8"] == 0
            path = OUTPUT / mode / row["id"] / f"{radius}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(result).save(path)
            report["rows"].append({"id": row["id"], "radius": radius, "mode": mode, "choices": selected,
                                   "uses_hidden_targets": mode in plan["target_assisted_modes"], "components": components,
                                   "metrics": metrics, "result_sha256": digest(path)})
        if (index + 1) % 24 == 0:
            print(json.dumps({"cases": index + 1, "unavailable": len(report["unavailable"])}), flush=True)
            (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["variants"] = []
    if not report["unavailable"]:
        base = aggregate(report["baseline_rows"])
        for radius, group in base.items():
            group["boundary_error_rgb8"] = float(np.mean([row["metrics"]["boundary_error_rgb8"] for row in report["baseline_rows"] if row["radius"] == int(radius)]))
        report["baseline_radii"] = base
        for mode in plan["modes"]:
            rows = [row for row in report["rows"] if row["mode"] == mode]
            groups = aggregate(rows)
            gates = plan["gates"]
            for radius, group in groups.items():
                group["boundary_error_rgb8"] = float(np.mean([row["metrics"]["boundary_error_rgb8"] for row in rows if row["radius"] == int(radius)]))
                group["passed"] = (group["missing_mae_rgb8"] <= base[radius]["missing_mae_rgb8"] * gates["each_radius_mae_ratio_max"]
                                   and group["gradient_error_rgb8"] <= base[radius]["gradient_error_rgb8"] * gates["each_radius_gradient_error_ratio_max"]
                                   and gates["each_radius_gradient_energy_ratio_min"] <= group["gradient_energy_ratio"] <= gates["each_radius_gradient_energy_ratio_max"]
                                   and group["boundary_error_rgb8"] <= base[radius]["boundary_error_rgb8"] * 1.05)
            report["variants"].append({"mode": mode, "radii": groups, "all_radius_gates_passed": all(row["passed"] for row in groups.values()),
                                       "components_with_no_texture_feasible_candidate": sum(not component["feasible_candidates"] for row in rows for component in row["components"])})
    report["completed"] = True
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"completed": True, "unavailable": len(report["unavailable"]), "variants": report["variants"], "report_sha256": digest(OUTPUT / "report.json")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    prepare() if parser.parse_args().action == "prepare" else run()
