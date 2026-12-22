"""Choose a candidate threshold using validation only; never silently relax constraints."""
import json

import numpy as np

from .candidate import Candidate
from .data import read_sample
from .metrics import PixelMetrics, prediction_tiles


def select_threshold(curve, minimum_precision, maximum_protected_rate):
    eligible = [row for row in curve if row["tp"] > 0
                and row["precision"] >= minimum_precision
                and row["worst_image_protected_false_positive_rate"] <= maximum_protected_rate]
    if not eligible:
        return None
    best = max(eligible, key=lambda row: (row["recall"], row["precision"], row["threshold"]))
    return best["threshold"]


def validation_curve(predict, data, root, tile, thresholds):
    totals = [PixelMetrics() for _ in thresholds]
    per_image = []
    for row in data["samples"]:
        if row["split"] != "validation":
            continue
        image, target, protected = read_sample(root, row)
        metrics = [PixelMetrics() for _ in thresholds]
        for area, probability in prediction_tiles(image, predict, tile):
            for index, threshold in enumerate(thresholds):
                for accumulator in (totals[index], metrics[index]):
                    accumulator.add(probability, target[area], protected[area], threshold)
        per_image.append({"id": row["id"], "curve": [
            {"threshold": threshold, **metric.result()} for threshold, metric in zip(thresholds, metrics)
        ]})
    if not per_image:
        raise ValueError("Validation split is empty.")
    curve = []
    for index, (threshold, metric) in enumerate(zip(thresholds, totals)):
        curve.append({"threshold": threshold, **metric.result(),
                      "worst_image_protected_false_positive_rate": max(
                          row["curve"][index]["protected_false_positive_rate"] for row in per_image)})
    return curve, per_image


def calibrate(args):
    thresholds = sorted(set(args.thresholds))
    if (not thresholds or len(thresholds) > 100 or not np.isfinite(thresholds).all()
            or min(thresholds) <= 0 or max(thresholds) >= 1):
        raise ValueError("Specify 1 to 100 finite thresholds strictly between 0 and 1.")
    if not 0 < args.min_precision <= 1 or not 0 <= args.max_protected_rate <= 1:
        raise ValueError("Invalid calibration constraints.")
    if args.output.exists():
        raise ValueError("Calibration output already exists; choose a new file to preserve the audit.")
    candidate = Candidate(args.model_dir)
    data, audit = candidate.dataset(args.manifest)
    curve, images = validation_curve(candidate.predict, data, args.manifest.resolve().parent,
                                     candidate.tile, thresholds)
    selected = select_threshold(curve, args.min_precision, args.max_protected_rate)
    report = {"format_version": 1, "purpose": "threshold-selection-on-validation-only",
              "split": "validation", "model_sha256": candidate.card["sha256"],
              "dataset_fingerprint": audit["fingerprint"], "tile_size": candidate.tile,
              "grouping_unit": audit["dataset"].get("grouping_unit", "subject"),
              "data_limitations": audit["limitations"],
              "constraints": {"minimum_precision": args.min_precision,
                              "maximum_per_image_protected_false_positive_rate": args.max_protected_rate},
              "selection_rule": "maximum recall, then precision, then threshold, among eligible points",
              "selected_threshold": selected,
              "status": "candidate-threshold-found" if selected is not None else "no-eligible-threshold",
              "curve": curve, "per_image": images, "production_enabled": False,
              "limitations": ["Validation tuning is not a test result or production approval.",
                              "Protection metrics cover only the annotated protected regions.",
                              "Threshold selection does not prove probability calibration."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": report["status"], "selected_threshold": selected}))
    return report


def load_policy(path, candidate, audit):
    policy = json.loads(path.read_text(encoding="utf-8"))
    if (policy.get("format_version") != 1 or policy.get("split") != "validation"
            or policy.get("purpose") != "threshold-selection-on-validation-only"
            or policy.get("production_enabled") is not False
            or policy.get("model_sha256") != candidate.card["sha256"]
            or policy.get("dataset_fingerprint") != audit["fingerprint"]
            or policy.get("tile_size") != candidate.tile):
        raise ValueError("Threshold policy does not match this model/dataset/validation protocol.")
    value = policy.get("selected_threshold")
    if (policy.get("status") != "candidate-threshold-found" or not isinstance(value, (int, float))
            or not np.isfinite(value) or not 0 < value < 1):
        raise ValueError("No eligible validation threshold. Do not silently substitute 0.5.")
    constraints = policy["constraints"]
    expected = select_threshold(policy["curve"], constraints["minimum_precision"],
                                constraints["maximum_per_image_protected_false_positive_rate"])
    if value != expected:
        raise ValueError("Threshold policy selection is inconsistent with its recorded curve.")
    return value, policy
