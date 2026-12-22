"""Finite mixing diagnostic with explicit separation of fixed and target-assisted results."""
import argparse
import json

import numpy as np
from PIL import Image

from beautystudio.model_store import ROOT, digest
from scripts.evaluate_local_repair import BASELINE, OUTPUT as GLOBAL, checked_evaluation, cases, aggregate
from scripts.evaluate_repair_regions import OUTPUT as LOCAL
from training.local_repair import observations
from training.repair_mixture import component_oracle, mix

PLAN = ROOT / "data/examples/native-repair-mixture-diagnostic-plan-v1.json"
OUTPUT = ROOT / ".artifacts/native-repair-mixture-diagnostic-v1"


def prepare():
    plan, _ = checked_evaluation()
    result = {"protocol": "native-repair-mixture-diagnostic-v1", "cases": 192,
              "contexts": ["global512", "local128"], "fixed_weights": [.25, .5, .75],
              "oracle_grid": "101 equally spaced CNN coefficients in [0,1], per connected mask component",
              "oracle_modes": ["minimum-rgb-error", "texture-constrained"],
              "texture_constraint": "Each component gradient-energy ratio 0.85..1.15; if target energy is zero, predicted energy must be zero. If no feasible grid weight exists, retain explicit infeasibility and use minimum RGB error.",
              "parent_summaries_sha256": {name: digest(ROOT / 'docs/results' / name) for name in (
                  "native-repair-v1.json", "native-repair-regions-v1.json")},
              "baseline_report_sha256": digest(BASELINE / "report.json"),
              "global_report_sha256": digest(GLOBAL / "report.json"), "local_report_sha256": digest(LOCAL / "report.json"),
              "code_sha256": {name: digest(ROOT / name) for name in ("training/repair_mixture.py", "scripts/diagnose_repair_mixture.py")},
              "gates": plan["gates"], "production_enabled": False, "new_training_steps": 0,
              "limitations": ["Oracles read the original hidden target and cannot be deployed or used as inference results.",
                              "Finite coefficient grid is not a continuous/spatial mixture bound.",
                              "Prior development subjects, checkpoint and contexts already inspected; exploratory only.",
                              "Original hidden pixels are not professional blemish-removal targets; texture energy is not perceptual naturalness."]}
    if PLAN.exists():
        if json.loads(PLAN.read_text(encoding="utf-8")) != result:
            raise ValueError("Existing diagnostic plan differs.")
    else:
        with PLAN.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN)}))


def checked_plan():
    _, manifest = checked_evaluation()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    for path, checksum in plan["code_sha256"].items():
        assert digest(ROOT / path) == checksum
    for name, checksum in plan["parent_summaries_sha256"].items():
        assert digest(ROOT / "docs/results" / name) == checksum
    for name, folder in (("baseline", BASELINE), ("global", GLOBAL), ("local", LOCAL)):
        assert digest(folder / "report.json") == plan[name + "_report_sha256"]
    return plan, manifest


def run():
    plan, manifest = checked_plan()
    OUTPUT.mkdir(exist_ok=False)
    reports = {"lama": json.loads((BASELINE / "report.json").read_text(encoding="utf-8")),
               "global512": json.loads((GLOBAL / "report.json").read_text(encoding="utf-8")),
               "local128": json.loads((LOCAL / "report.json").read_text(encoding="utf-8"))}
    indexed = {name: {(row["id"], row["radius"]): row for row in report["rows"]} for name, report in reports.items()}
    result = {"plan_sha256": digest(PLAN), "completed": False, "rows": [], "production_enabled": False,
              "target_assisted_results_are_inference": False, "professional_quality_verified": False}
    for index, (row, case, source, holes) in enumerate(cases(manifest)):
        key = (row["id"], case["radius"])
        path = BASELINE / row["id"] / f'{case["radius"]}.png'
        assert digest(path) == indexed["lama"][key]["result_sha256"]
        lama = np.asarray(Image.open(path))
        for context, folder in (("global512", GLOBAL), ("local128", LOCAL)):
            path = folder / row["id"] / f'{case["radius"]}.png'
            assert digest(path) == indexed[context][key]["result_sha256"]
            learned = np.asarray(Image.open(path))
            for weight in plan["fixed_weights"]:
                blended = mix(lama, learned, weight)
                result["rows"].append({"id": row["id"], "radius": case["radius"], "context": context,
                                       "mode": f"fixed-{weight}", "uses_hidden_targets": False,
                                       "metrics": observations(source, blended, holes)})
            for constrained in (False, True):
                blended, coefficients, components = component_oracle(source, lama, learned, holes, constrained)
                assert np.array_equal(mix(lama, learned, coefficients), blended)
                mode = "texture-constrained" if constrained else "minimum-rgb-error"
                destination = OUTPUT / context / row["id"]
                destination.mkdir(parents=True, exist_ok=True)
                path = destination / f'{case["radius"]}-{mode}.png'
                Image.fromarray(blended).save(path)
                result["rows"].append({"id": row["id"], "radius": case["radius"], "context": context, "mode": mode,
                                       "uses_hidden_targets": True, "components": components,
                                       "result_sha256": digest(path), "metrics": observations(source, blended, holes)})
        if (index + 1) % 24 == 0:
            print(json.dumps({"cases": index + 1}), flush=True)
    result["variants"] = []
    for context in plan["contexts"]:
        for mode in [f"fixed-{weight}" for weight in plan["fixed_weights"]] + plan["oracle_modes"]:
            rows = [row for row in result["rows"] if row["context"] == context and row["mode"] == mode]
            groups = aggregate(rows)
            for radius, metrics in groups.items():
                baseline = reports["lama"]["variants"][radius]
                metrics["mae_ratio_to_lama"] = metrics["missing_mae_rgb8"] / baseline["missing_mae_rgb8"]
                metrics["gradient_error_ratio_to_lama"] = metrics["gradient_error_rgb8"] / baseline["gradient_error_rgb8"]
                metrics["passed"] = (metrics["mae_ratio_to_lama"] <= plan["gates"]["each_radius_mae_ratio_max"]
                                      and metrics["gradient_error_ratio_to_lama"] <= plan["gates"]["each_radius_gradient_error_ratio_max"]
                                      and .85 <= metrics["gradient_energy_ratio"] <= 1.15 and metrics["outside_max_rgb8"] == 0)
            components = [component for row in rows for component in row.get("components", [])]
            result["variants"].append({"context": context, "mode": mode, "uses_hidden_targets": mode in plan["oracle_modes"],
                                       "radii": groups, "all_radius_gates_passed": all(value["passed"] for value in groups.values()),
                                       "components": len(components), "infeasible_components": sum(row["texture_feasible_weights"] == 0 for row in components),
                                       "selected_components_outside_texture_constraint": sum(not row["texture_constraint_met"] for row in components)})
    result["completed"] = True
    (OUTPUT / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"completed": True, "variants": result["variants"], "report_sha256": digest(OUTPUT / "report.json")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    prepare() if parser.parse_args().action == "prepare" else run()
