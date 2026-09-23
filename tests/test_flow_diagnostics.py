"""The numpy diagnostics of robustness_bound/flow_deviation on inputs whose answers are known by hand."""

import numpy as np
import pytest

from vla_flow_robustness.robustness_bound.flow_deviation import (
    n_eff,
    prediction_error,
    rms,
    rms_interval,
)


def test_n_eff_is_the_count_when_every_draw_weighs_the_same():
    x = np.ones((16, 3))
    assert n_eff(x) == pytest.approx(16.0)


def test_n_eff_falls_to_one_when_a_single_draw_carries_the_second_moment():
    x = np.zeros((512, 4))
    x[7] = 1.0
    assert n_eff(x) == pytest.approx(1.0)


def test_n_eff_counts_the_draws_that_actually_contribute():
    x = np.zeros((100, 2))
    x[:4] = 1.0                                     # four equal draws, the rest exactly zero
    assert n_eff(x) == pytest.approx(4.0)


def test_rms_interval_brackets_the_rms_and_collapses_when_every_draw_agrees():
    x = np.full((256, 3), 2.0)
    lo, hi = rms_interval(x)
    assert lo == pytest.approx(rms(x)) and hi == pytest.approx(rms(x))


def test_prediction_error_is_zero_for_a_perfect_prediction():
    d = np.random.default_rng(0).normal(size=(64, 7))
    e = prediction_error(d, d)
    assert e["rel"] == pytest.approx(0.0) and e["rel_median"] == pytest.approx(0.0)
    assert e["corr"] == pytest.approx(1.0)


def test_prediction_error_reports_nan_rather_than_dividing_by_a_zero_deviation():
    z = np.zeros((8, 7))
    assert np.isnan(prediction_error(z, z)["rel"])


def test_prediction_error_separates_the_rms_ratio_from_the_median_under_a_heavy_tail():
    """One draw with a large error moves the rms ratio far more than the median: the n_eff warning in numbers."""
    d = np.ones((100, 1))
    d_hat = d.copy()
    d_hat[0] = 50.0
    e = prediction_error(d_hat, d)
    assert e["rel"] > 4.0 and e["rel_median"] == pytest.approx(0.0)
    assert e["n_eff"] < 5.0
def test_n_eff_of_an_exactly_zero_term_is_nan_rather_than_a_divide_by_zero():
    """e^zz and e^zc are structurally zero at the first flow step, so their n_eff is undefined, not infinite."""
    assert np.isnan(n_eff(np.zeros((32, 7))))
