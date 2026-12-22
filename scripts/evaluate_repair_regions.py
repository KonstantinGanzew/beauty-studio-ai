"""Fixed post-training context diagnostic, without changing weights or selecting thresholds."""
import argparse
import json

import numpy as np
from PIL import Image

from beautystudio.model_store import ROOT, digest
from scripts.evaluate_local_repair import PLAN as PARENT_PLAN, checked_evaluation, cases, aggregate
from training.repair_candidate import RepairCandidate
from training.repair_regions import repair_regions
from training.train_local_repair import OUTPUT as TRAINING

PLAN = ROOT / "data/examples/native-repair-regions-plan-v1.json"
OUTPUT = ROOT / ".artifacts/native-repair-regions-v1"


def prepare():
    checked_evaluation()
    parent = ROOT / "docs/results/native-repair-v1.json"
    summary = json.loads(parent.read_text(encoding="utf-8"))
    assert summary["completed"]
    plan = {"protocol": "native-repair-regions-v1", "parent_plan_sha256": digest(PARENT_PLAN),
            "parent_summary_sha256": digest(parent), "model_card_sha256": digest(TRAINING / "onnx/model.json"),
            "context": 128, "case_count": 192, "component_max_side": 64, "device": "dml",
            "method": "Input-mask connected components, native 128 window centered on each component bounding box. All hidden pixels zeroed before any reflection padding. Apply each result only to its component.",
            "development_followup": True, "new_training_steps": 0, "quality_based_case_selection": False,
            "reason": "Training used 128 context, initial inference 512. Test context mismatch separately from texture loss.",
            "production_enabled": False, "code_sha256": {name: digest(ROOT / name) for name in (
                "training/repair_regions.py", "training/repair_candidate.py", "scripts/evaluate_repair_regions.py")}}
    if PLAN.exists():
        if json.loads(PLAN.read_text(encoding="utf-8")) != plan:
            raise ValueError("Region plan differs.")
    else:
        with PLAN.open("x", encoding="utf-8") as stream:
            json.dump(plan, stream, indent=2)
    print(json.dumps({"plan_sha256": digest(PLAN)}))


def run():
    from training.local_repair import observations
    _, manifest = checked_evaluation()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    assert plan["parent_plan_sha256"] == digest(PARENT_PLAN)
    parent = ROOT / "docs/results/native-repair-v1.json"
    assert digest(parent) == plan["parent_summary_sha256"]
    assert digest(TRAINING / "onnx/model.json") == plan["model_card_sha256"]
    for path, checksum in plan["code_sha256"].items():
        assert digest(ROOT / path) == checksum
    OUTPUT.mkdir(exist_ok=False)
    candidate = RepairCandidate(TRAINING / "onnx", "dml", profile_prefix=OUTPUT / "onnx")
    report = {"plan_sha256": digest(PLAN), "completed": False, "rows": [], "production_enabled": False,
              "professional_quality_verified": False}
    try:
        for row, case, source, holes in cases(manifest):
            raw = repair_regions(source, holes, candidate.predict)
            result = np.rint(raw * 255).astype(np.uint8)
            folder = OUTPUT / row["id"]
            folder.mkdir(exist_ok=True)
            path = folder / f'{case["radius"]}.png'
            Image.fromarray(result).save(path)
            np.save(path.with_suffix(".npy"), raw, allow_pickle=False)
            report["rows"].append({"id": row["id"], "radius": case["radius"], "result_sha256": digest(path),
                                   "raw_sha256": digest(path.with_suffix(".npy")), "metrics": observations(source, result, holes)})
        report["variants"] = aggregate(report["rows"])
        report["actual_device"], report["fallback"] = candidate.device, candidate.fallback
    finally:
        candidate.close()
    from pathlib import Path
    from collections import Counter
    providers = Counter()
    report["profiles"] = []
    for item in candidate.profile_paths:
        path = Path(item)
        report["profiles"].append({"path": path.name, "sha256": digest(path)})
        for event in json.loads(path.read_text(encoding="utf-8")):
            provider = event.get("args", {}).get("provider")
            if provider:
                providers[provider] += 1
    report["provider_kernel_events"] = dict(providers)
    assert providers["DmlExecutionProvider"] > 0 and not report["fallback"]
    # Verify every saved result and replay the first/last case with a fresh CPU runner.
    cpu = RepairCandidate(TRAINING / "onnx", "cpu")
    report["cpu_replays"] = []
    try:
        for index, (record, (row, case, source, holes)) in enumerate(zip(report["rows"], cases(manifest), strict=True)):
            path = OUTPUT / row["id"] / f'{case["radius"]}.png'
            assert digest(path) == record["result_sha256"] and digest(path.with_suffix(".npy")) == record["raw_sha256"]
            raw = np.load(path.with_suffix(".npy"), allow_pickle=False)
            saved = np.asarray(Image.open(path))
            assert np.array_equal(np.rint(raw * 255).astype(np.uint8), saved)
            assert observations(source, saved, holes) == record["metrics"]
            assert np.array_equal(saved[~holes], source[~holes])
            if index in (0, 2, 189, 191):
                repeated = repair_regions(source, holes, cpu.predict)
                difference = float(np.abs(raw - repeated).max())
                assert difference < 1 / 255
                report["cpu_replays"].append({"id": row["id"], "radius": case["radius"], "cpu_dml_max_abs": difference})
    finally:
        cpu.close()
    assert aggregate(report["rows"]) == report["variants"]
    report["completed"] = True
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (ROOT / "docs/results/native-repair-regions-v1.json").open("x", encoding="utf-8") as stream:
        json.dump({**report, "report_sha256": digest(OUTPUT / "report.json")}, stream, indent=2)
    print(json.dumps({"completed": True, "variants": report["variants"], "report_sha256": digest(OUTPUT / "report.json")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    prepare() if parser.parse_args().action == "prepare" else run()
