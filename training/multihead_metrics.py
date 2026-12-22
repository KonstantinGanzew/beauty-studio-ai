"""Sparse localization statistics for learned defect masks, with unknown pixels separate."""
import numpy as np


def localization(probability, labels, threshold=.5):
    if (probability.shape != labels.shape or probability.dtype != np.float32 or labels.dtype != np.uint8
            or not np.isfinite(probability).all() or probability.min() < 0 or probability.max() > 1
            or not np.isin(labels, (0, 1, 255)).all() or not 0 < threshold < 1):
        raise ValueError("Invalid learned mask or sparse labels.")
    predicted = probability >= threshold
    result = {}
    for name, value in (("candidate", 1), ("retain", 0), ("unknown", 255)):
        selected = labels == value
        count = int(selected.sum())
        result[name] = {"pixels": count, "selected_pixels": int((predicted & selected).sum()),
                        "mean_score": float(probability[selected].mean()) if count else None}
    return result


def aggregate_localization(rows):
    if not rows:
        raise ValueError("No localization measurements.")
    output = {"images": len(rows), "groups": {}}
    for name in ("candidate", "retain", "unknown"):
        total = sum(row[name]["pixels"] for row in rows)
        selected = sum(row[name]["selected_pixels"] for row in rows)
        output["groups"][name] = {"pixels": total, "selected_pixels": selected,
                                  "selected_fraction": selected / total if total else None}
    retained = [row["retain"] for row in rows if row["retain"]["pixels"]]
    worst = max((row["selected_pixels"] / row["pixels"] for row in retained), default=None)
    positive = output["groups"]["candidate"]["selected_fraction"]
    negative = output["groups"]["retain"]["selected_fraction"]
    output["worst_retained_selected_fraction"] = worst
    output["localization_gate_passed"] = (positive is not None and negative is not None and positive >= .7
                                           and negative <= .02 and worst <= .05)
    output["restoration_quality_established"] = False
    return output
