"""Native context windows and sparse edit-footprint metrics; never restoration quality."""
import numpy as np


def native_window(array, origin, size, reflect=False):
    """Keep every in-bounds pixel unchanged; RGB may reflect, mask padding is always zero."""
    if array.ndim not in (2, 3) or min(array.shape[:2]) < 2 or size not in (384, 1024):
        raise ValueError("Invalid native context array or size.")
    if len(origin) != 2 or any(type(value) is not int for value in origin):
        raise ValueError("Integer native origin required.")
    x, y = origin
    height, width = array.shape[:2]
    left, top, right, bottom = max(0, -x), max(0, -y), max(0, x + size - width), max(0, y + size - height)
    padding = [(top, bottom), (left, right)] + ([(0, 0)] if array.ndim == 3 else [])
    padded = np.pad(array, padding, mode="reflect" if reflect else "constant")
    result = padded[y + top:y + top + size, x + left:x + left + size].copy()
    if result.shape[:2] != (size, size):
        raise ValueError("Native window falls outside its padded image.")
    return result


def footprint(source, result, labels, support, thresholds=(1, 3, 8)):
    if (source.dtype != np.uint8 or result.dtype != np.uint8 or source.shape != result.shape
            or source.ndim != 3 or source.shape[2] != 3 or labels.dtype != np.uint8
            or labels.shape != source.shape[:2] or support.shape != labels.shape
            or support.dtype != np.bool_ or not np.isin(labels, (0, 1, 255)).all()):
        raise ValueError("Expected aligned RGB8 and sparse candidate/retain/unknown labels.")
    delta = np.abs(result.astype(np.int16) - source.astype(np.int16))
    magnitude = delta.max(axis=2)
    groups = {"candidate": labels == 1, "retain": labels == 0, "unknown": labels == 255}
    result_metrics = {"outside_support_max_rgb8": int(magnitude[~support].max(initial=0)), "groups": {}}
    for name, selected in groups.items():
        total = int(selected.sum())
        result_metrics["groups"][name] = {
            "pixels": total, "inside_support_pixels": int((selected & support).sum()),
            "mean_abs_rgb8": float(delta[selected].mean()) if total else None,
            "max_abs_rgb8": int(magnitude[selected].max()) if total else None,
            "changed_pixels": {str(threshold): int(((magnitude >= threshold) & selected).sum()) for threshold in thresholds}}
    return result_metrics


def aggregate(records, threshold=3):
    """Pool counts only over explicit annotations; unknown remains a separate observation."""
    if not records:
        raise ValueError("Empty footprint cohort.")
    output = {"images": len(records), "threshold_rgb8": threshold, "groups": {},
              "outside_support_max_rgb8": max(row["outside_support_max_rgb8"] for row in records)}
    for name in ("candidate", "retain", "unknown"):
        counts = [row["groups"][name] for row in records]
        total = sum(row["pixels"] for row in counts)
        changed = sum(row["changed_pixels"][str(threshold)] for row in counts)
        supported = sum(row["inside_support_pixels"] for row in counts)
        output["groups"][name] = {"pixels": total, "changed_pixels": changed, "inside_support_pixels": supported,
                                  "changed_fraction": changed / total if total else None,
                                  "inside_support_fraction": supported / total if total else None,
                                  "mean_abs_rgb8": sum(row["mean_abs_rgb8"] * row["pixels"] for row in counts if row["pixels"]) / total if total else None}
    retained = [row["groups"]["retain"] for row in records if row["groups"]["retain"]["pixels"]]
    output["worst_retained_changed_fraction"] = max((row["changed_pixels"][str(threshold)] / row["pixels"] for row in retained), default=None)
    positive = output["groups"]["candidate"]["changed_fraction"]
    negative = output["groups"]["retain"]["changed_fraction"]
    output["footprint_gate_passed"] = (positive is not None and negative is not None and positive >= .7
                                        and negative <= .02 and output["worst_retained_changed_fraction"] <= .05
                                        and output["outside_support_max_rgb8"] == 0)
    output["restoration_quality_established"] = False
    return output
