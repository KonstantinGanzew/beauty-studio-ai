"""Offline ranking fit measurements; reference costs are never inference features."""
import numpy as np


def log_distribution(values):
    shifted = values - np.max(values)
    return shifted - np.log(np.exp(shifted).sum())


def ranking_statistics(scores, costs, feasible):
    scores, costs, feasible = np.asarray(scores, dtype=np.float64), np.asarray(costs, dtype=np.float64), np.asarray(feasible)
    if (scores.ndim != 1 or not len(scores) or scores.shape != costs.shape or scores.shape != feasible.shape
            or feasible.dtype != bool or not np.isfinite(scores).all() or not np.isfinite(costs).all()):
        raise ValueError("Aligned nonempty finite scores/costs and boolean feasibility are required.")
    predicted_log, target_log = log_distribution(scores), log_distribution(-costs)
    predicted, target = np.exp(predicted_log), np.exp(target_log)
    target_entropy = float(-np.sum(target * target_log))
    predicted_entropy = float(-np.sum(predicted * predicted_log))
    divergence = float(np.sum(target * (target_log - predicted_log)))
    assert divergence >= -1e-10
    chosen, oracle = int(scores.argmax()), int(costs.argmin())
    order = np.argsort(-scores, kind="stable")
    correlation = float(np.corrcoef(scores, -costs)[0, 1]) if scores.std() > 0 and costs.std() > 0 else None
    return {"candidates": len(scores), "choice": chosen, "oracle": oracle,
            "cost_rgb8": float(costs[chosen]), "oracle_cost_rgb8": float(costs[oracle]),
            "cost_regret_rgb8": float(costs[chosen] - costs[oracle]),
            "uniform_expected_cost_rgb8": float(costs.mean()), "target_expected_cost_rgb8": float(target @ costs),
            "predicted_expected_cost_rgb8": float(predicted @ costs),
            "kl_target_to_predicted": max(0., divergence), "cross_entropy": float(-np.sum(target * predicted_log)),
            "target_entropy": target_entropy, "predicted_entropy": predicted_entropy,
            "target_effective_candidate_fraction": float(np.exp(target_entropy) / len(scores)),
            "predicted_effective_candidate_fraction": float(np.exp(predicted_entropy) / len(scores)),
            "selected_probability": float(predicted[chosen]),
            "selected_target_probability": float(target[chosen]),
            "score_margin": float(scores[order[0]] - scores[order[1]]) if len(order) > 1 else 0.,
            "score_negative_cost_correlation": correlation,
            "oracle_cost_matched": bool(costs[chosen] - costs[oracle] <= 1e-6),
            "top5_contains_minimum_cost": bool(costs[order[:5]].min() - costs[oracle] <= 1e-6),
            "selected_texture_feasible": bool(feasible[chosen])}


def aggregate(rows, field):
    if not rows:
        raise ValueError("Nonempty rows required.")
    metrics = [row[field] for row in rows]
    result = {"groups": len(rows), "subjects": len({row["subject_id"] for row in rows}),
              "candidates": sum(row["candidates"] for row in metrics)}
    for key in metrics[0]:
        if key in ("choice", "oracle", "candidates", "global_group_choice"):
            continue
        values = [row[key] for row in metrics if row[key] is not None]
        result["mean_" + key] = float(np.mean(values)) if values else None
    result["p95_cost_regret_rgb8"] = float(np.quantile([row["cost_regret_rgb8"] for row in metrics], .95))
    result["weighting"] = "Equal weight per component; correlations omit constant-score/cost groups."
    return result
