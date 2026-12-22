"""Predeclared synthetic-response checks; these never approve Photoshop deployment."""
import argparse
import json
from pathlib import Path

import numpy as np


def component_check(report):
    corrections = [row for row in report["per_image"] if row["pair_kind"] == "correction"]
    identities = [row for row in report["per_image"] if row["pair_kind"] == "identity"]
    before, after = report["correction_target_error_before"], report["correction_target_error_after"]
    mean_identity, worst_identity = report["mean_identity_rgb_change"], report["worst_identity_mean_rgb_change"]
    values = (before, after, mean_identity, worst_identity)
    valid = all(value is not None and np.isfinite(value) and value >= 0 for value in values)
    ratio = after / before if valid and before > 1e-4 else None
    checks = {"sufficient_controls": len(corrections) >= 16 and len(identities) >= 8,
              "correction_error_reduced_at_least_10_percent": ratio is not None and ratio <= .9,
              "mean_identity_change_at_most_half_rgb8_level": valid and mean_identity <= .5,
              "worst_identity_change_at_most_one_rgb8_level": valid and worst_identity <= 1,
              "outside_and_protected_exact": report["outside_max_rgb_error"] == report["protected_max_rgb_error"] == 0}
    return {"module": report["task"], "split": report["split"], "model_sha256": report["model_sha256"],
            "correction_pairs": len(corrections), "identity_controls": len(identities),
            "correction_error_before": before, "correction_error_after": after, "after_before_ratio": ratio,
            "mean_identity_rgb_change": mean_identity, "worst_identity_mean_rgb_change": worst_identity,
            "checks": checks, "synthetic_component_check": "pass" if all(checks.values()) else "fail",
            "production_enabled": False, "professional_quality_evaluated": False,
            "limitation": "Known synthetic corruptions on real face crops, not professional retouch or body evaluation."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Use a new report path.")
    results = [component_check(json.loads(path.read_text(encoding="utf-8"))) for path in args.reports]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"protocol": "portrait-photometric-component-v1", "results": results},
                                      indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(results, indent=2))
