"""Reconstruct fixed/oracle mixtures from recorded coefficients without choosing them again."""
import json

import cv2
import numpy as np
from PIL import Image

from beautystudio.model_store import ROOT, digest
from scripts.diagnose_repair_mixture import OUTPUT, PLAN, checked_plan
from scripts.evaluate_local_repair import BASELINE, OUTPUT as GLOBAL, cases
from scripts.evaluate_repair_regions import OUTPUT as LOCAL
from training.local_repair import observations


def verify():
    plan, manifest = checked_plan()
    report_path = OUTPUT / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["completed"] and report["plan_sha256"] == digest(PLAN)
    assert not report["production_enabled"] and not report["target_assisted_results_are_inference"]
    rows = {(row["id"], row["radius"], row["context"], row["mode"]): row for row in report["rows"]}
    count, saved, components = 0, 0, 0
    for row, case, source, holes in cases(manifest):
        radius = case["radius"]
        lama = np.asarray(Image.open(BASELINE / row["id"] / f"{radius}.png"))
        number, labels = cv2.connectedComponents(holes.astype(np.uint8), connectivity=8)
        for context, folder in (("global512", GLOBAL), ("local128", LOCAL)):
            learned = np.asarray(Image.open(folder / row["id"] / f"{radius}.png"))
            for mode in [f"fixed-{value}" for value in plan["fixed_weights"]] + plan["oracle_modes"]:
                record = rows[(row["id"], radius, context, mode)]
                if mode.startswith("fixed-"):
                    alpha = float(mode.removeprefix("fixed-"))
                    assert not record["uses_hidden_targets"]
                else:
                    alpha = np.zeros(holes.shape, np.float64)
                    assert record["uses_hidden_targets"] and len(record["components"]) == number - 1
                    for component in record["components"]:
                        selected = labels == component["label"]
                        assert int(selected.sum()) == component["pixels"]
                        alpha[selected] = component["weight"]
                        components += 1
                    alpha = alpha[..., None]
                expected = np.round(lama.astype(np.float64) + alpha * (learned.astype(np.float64) - lama)).clip(0, 255).astype(np.uint8)
                assert observations(source, expected, holes) == record["metrics"]
                assert np.array_equal(expected[~holes], source[~holes])
                if record["uses_hidden_targets"]:
                    path = OUTPUT / context / row["id"] / f"{radius}-{mode}.png"
                    assert digest(path) == record["result_sha256"] and np.array_equal(np.asarray(Image.open(path)), expected)
                    saved += 1
                count += 1
    assert count == 1920 and saved == 768 and components == 2304
    result = {"completed": True, "plan_sha256": digest(PLAN), "report_sha256": digest(report_path),
              "reconstructed_metrics": count, "saved_images_verified": saved, "recorded_components_reconstructed": components,
              "variants": report["variants"], "production_enabled": False, "professional_quality_verified": False,
              "oracle_results_use_hidden_targets": True, "limitations": plan["limitations"],
              "code_sha256": digest(ROOT / "scripts/verify_repair_mixture.py")}
    destination = ROOT / "docs/results/native-repair-mixture-diagnostic-v1.json"
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({"completed": True, "metrics_reconstructed": count, "saved_images_verified": saved,
                      "summary_sha256": digest(destination)}))


if __name__ == "__main__":
    verify()
