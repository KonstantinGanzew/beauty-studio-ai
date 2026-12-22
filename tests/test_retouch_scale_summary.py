import pytest

from scripts.summarize_retouchformer_scale import size_gate


def row(scale, gain):
    return {'control': {'radius_scale': scale}, 'introduced_error_reduction': gain}


def test_scale_gate_does_not_hide_a_small_defect_regression_with_a_large_defect_gain():
    result = size_gate([row(1, .2), row(3, .6)], [row(1, .3), row(3, .2)])
    assert not result['1']['nonregression'] and result['3']['nonregression']


def test_scale_gate_rejects_missing_or_unmatched_groups():
    with pytest.raises(ValueError):
        size_gate([row(1, .5)], [row(1, .4), row(3, .4)])
