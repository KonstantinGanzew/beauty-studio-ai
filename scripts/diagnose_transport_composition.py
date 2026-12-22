"""Evaluate classical boundary fitting before any learned donor ranking."""
import argparse
from dataclasses import replace
import json

import numpy as np
from PIL import Image

from beautystudio.model_store import ROOT, digest
from scripts.diagnose_repair_transport import OUTPUT as PARENT, PLAN as PARENT_PLAN, checked as parent_checked
from scripts.evaluate_local_repair import aggregate, cases
from scripts.evaluate_repair_texture import flat_cases
from training.data import local_path
from training.local_repair import observations
from training.repair_transport import SIDE, candidates, compose, target_costs, boundary_observations
from training.transport_composition import harmonize
from training.train_local_repair import DATA

PLAN = ROOT / "data/examples/native-transport-composition-plan-v1.json"
OUTPUT = ROOT / ".artifacts/native-transport-composition-v1"


def corrected_groups(source, holes, skin):
    groups = candidates(source, holes, skin)
    result = []
    for group in groups:
        x, y = group.origin_xy
        observed = source[y:y + SIDE, x:x + SIDE].copy()
        observed[holes[y:y + SIDE, x:x + SIDE]] = 0
        donors = harmonize(observed, group.support, group.donors)
        inputs = group.inputs.copy()
        inputs[:, 3:6] = donors.transpose(0, 3, 1, 2)
        result.append(replace(group, donors=donors, inputs=inputs))
    return result


def prepare():
    parent, _ = parent_checked()
    plan = {"protocol": "native-transport-composition-v1", "parent_plan_sha256": digest(PARENT_PLAN),
            "parent_report_sha256": digest(PARENT / "report.json"), "modes": parent["modes"], "gates": parent["gates"],
            "composition": "Classical 4-neighbour Dirichlet solve for donor/observed boundary differences; RGB8 rounding/clipping; exact outside mask. This is not AI.",
            "source_reference": "https://doi.org/10.1145/1201775.882269",
            "extra_gate": parent["extra_gate"], "flat_controls": json.loads((ROOT / "data/examples/native-repair-texture-plan-v1.json").read_text(encoding="utf-8"))["flat_controls"],
            "code_sha256": {name: digest(ROOT / name) for name in ("training/transport_composition.py", "scripts/diagnose_transport_composition.py")},
            "limitations": parent["limitations"], "production_enabled": False, "professional_quality_verified": False}
    with PLAN.open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN)}))


def checked():
    _, manifest = parent_checked()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    assert digest(PARENT_PLAN) == plan["parent_plan_sha256"] and digest(PARENT / "report.json") == plan["parent_report_sha256"]
    for path, checksum in plan["code_sha256"].items():
        assert digest(ROOT / path) == checksum
    return plan, manifest


def radius_groups(rows, base, gates):
    groups = aggregate(rows)
    for radius, group in groups.items():
        group["boundary_error_rgb8"] = float(np.mean([row["metrics"]["boundary_error_rgb8"] for row in rows if row["radius"] == int(radius)]))
        group["passed"] = (group["missing_mae_rgb8"] <= base[radius]["missing_mae_rgb8"] * gates["each_radius_mae_ratio_max"]
                           and group["gradient_error_rgb8"] <= base[radius]["gradient_error_rgb8"] * gates["each_radius_gradient_error_ratio_max"]
                           and gates["each_radius_gradient_energy_ratio_min"] <= group["gradient_energy_ratio"] <= gates["each_radius_gradient_energy_ratio_max"]
                           and group["boundary_error_rgb8"] <= base[radius]["boundary_error_rgb8"] * 1.05)
    return groups


def run():
    plan, manifest = checked()
    OUTPUT.mkdir(exist_ok=False)
    parent = json.loads((PARENT / "report.json").read_text(encoding="utf-8"))
    report = {"plan_sha256": digest(PLAN), "completed": False, "rows": [], "flat_controls": [],
              "production_enabled": False, "professional_quality_verified": False, "neural_model_trained": False}
    for index, (row, case, source, holes) in enumerate(cases(manifest)):
        path = local_path(DATA, row["skin"])
        assert digest(path) == row["skin_sha256"]
        skin = np.asarray(Image.open(path)) > 0
        groups = corrected_groups(source, holes, skin)
        choices = {mode: [] for mode in plan["modes"]}
        components = []
        for group in groups:
            costs = target_costs(source, group)
            x, y = group.origin_xy
            original = source[y:y + SIDE, x:x + SIDE]
            metrics = [observations(original, donor, group.support) for donor in group.donors]
            feasible = [i for i, item in enumerate(metrics) if item["gradient_energy_ratio"] is not None and .85 <= item["gradient_energy_ratio"] <= 1.15]
            if metrics[0]["target_gradient_rgb8"] == 0:
                feasible = [i for i, item in enumerate(metrics) if item["result_gradient_rgb8"] == 0]
            choices["boundary"].append(int(group.boundary_scores.argmin()))
            choices["target-cost"].append(int(costs.argmin()))
            choices["target-texture-constrained"].append(min(feasible, key=lambda i: costs[i]) if feasible else int(costs.argmin()))
            components.append({"origin_xy": list(group.origin_xy), "offsets_xy": group.offsets_xy, "corrections_rgb8": group.corrections_rgb8,
                               "boundary_scores": group.boundary_scores.tolist(), "target_costs": costs.tolist(), "feasible_candidates": feasible,
                               "gradient_energy_ratios": [item["gradient_energy_ratio"] for item in metrics]})
        for mode, selected in choices.items():
            result = compose(source, groups, selected)
            measured = {**observations(source, result, holes), **boundary_observations(source, result, holes)}
            assert measured["outside_max_rgb8"] == 0
            path = OUTPUT / mode / row["id"] / f'{case["radius"]}.png'
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(result).save(path)
            report["rows"].append({"id": row["id"], "radius": case["radius"], "mode": mode, "choices": selected,
                                   "uses_hidden_targets": mode != "boundary", "components": components,
                                   "metrics": measured, "result_sha256": digest(path)})
        if (index + 1) % 24 == 0:
            print(json.dumps({"cases": index + 1}), flush=True)
            (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for identifier, colour, radius, source, holes in flat_cases(plan["flat_controls"]):
        groups = corrected_groups(source, holes, np.ones(holes.shape, bool))
        count = 0
        for group in groups:
            x, y = group.origin_xy
            expected = source[y:y + SIDE, x:x + SIDE][group.support]
            assert all(np.array_equal(donor[group.support], expected) for donor in group.donors)
            count += len(group.donors)
        report["flat_controls"].append({"id": identifier, "colour": colour, "radius": radius, "exact_donors": count})
    report["variants"] = []
    for mode in plan["modes"]:
        rows = [row for row in report["rows"] if row["mode"] == mode]
        groups = radius_groups(rows, parent["baseline_radii"], plan["gates"])
        report["variants"].append({"mode": mode, "radii": groups, "all_radius_gates_passed": all(row["passed"] for row in groups.values()),
                                   "components_with_no_texture_feasible_candidate": sum(not component["feasible_candidates"] for row in rows for component in row["components"])})
    report["completed"] = True
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"completed": True, "variants": report["variants"], "report_sha256": digest(OUTPUT / "report.json")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    prepare() if parser.parse_args().action == "prepare" else run()
