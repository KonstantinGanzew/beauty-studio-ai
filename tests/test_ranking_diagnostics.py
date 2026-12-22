import numpy as np
import pytest

from training.ranking_diagnostics import aggregate, ranking_statistics


def test_target_distribution_has_zero_divergence_and_tied_minima_are_valid():
    costs = np.array([1., 1., 3.])
    actual = ranking_statistics(-costs, costs, np.array([True, True, False]))
    assert actual["kl_target_to_predicted"] == pytest.approx(0., abs=1e-12)
    assert actual["cross_entropy"] == pytest.approx(actual["target_entropy"])
    assert actual["predicted_expected_cost_rgb8"] == pytest.approx(actual["target_expected_cost_rgb8"])
    tied = ranking_statistics(np.array([1., 2., 0.]), costs, np.ones(3, bool))
    assert tied["choice"] == 1 and tied["oracle"] == 0 and tied["oracle_cost_matched"]
    assert tied["cost_regret_rgb8"] == 0 and tied["top5_contains_minimum_cost"]


def test_confident_wrong_choice_is_penalized_without_numerical_overflow():
    actual = ranking_statistics(np.array([10000., -10000.]), np.array([4., 0.]), np.array([False, True]))
    assert actual["cost_regret_rgb8"] == 4 and actual["selected_probability"] == 1
    assert actual["kl_target_to_predicted"] > 19000 and not actual["selected_texture_feasible"]
    assert actual["score_negative_cost_correlation"] == pytest.approx(-1.)
    singleton = ranking_statistics(np.array([5.]), np.array([2.]), np.array([True]))
    assert singleton["kl_target_to_predicted"] == 0 and singleton["score_margin"] == 0
    assert singleton["score_negative_cost_correlation"] is None
    with pytest.raises(ValueError):
        ranking_statistics(np.array([np.nan]), np.array([1.]), np.array([True]))
    with pytest.raises(ValueError):
        ranking_statistics(np.array([0.]), np.array([1.]), np.array([1]))


def test_aggregation_weights_components_equally_not_candidate_counts():
    a = ranking_statistics(np.array([1.]), np.array([2.]), np.array([True]))
    b = ranking_statistics(np.array([1., 2., 3.]), np.array([0., 1., 4.]), np.ones(3, bool))
    result = aggregate([{"subject_id": "a", "full": a}, {"subject_id": "b", "full": b}], "full")
    assert result["groups"] == 2 and result["subjects"] == 2 and result["candidates"] == 4
    assert result["mean_cost_regret_rgb8"] == 2
    assert result["mean_cost_rgb8"] == 3
