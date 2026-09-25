"""Matching ||Delta c||_F across families (frame_analysis/context_shift)."""

import numpy as np
import pytest

from vla_flow_robustness.frame_analysis.context_shift import common_targets, invert


def test_invert_is_exact_on_a_power_law_ladder():
    du = np.geomspace(1e-3, 100, 40)
    dc = 3.0 * du**1.5                                       # log-log linear: interpolation is exact
    for target in (0.01, 0.7, 12.0, 500.0):
        assert invert(du, dc, target) == pytest.approx((target / 3.0) ** (1 / 1.5), rel=1e-12)


def test_invert_takes_the_first_crossing_and_refuses_unreachable_targets():
    du = np.array([1.0, 2.0, 4.0, 8.0])
    dc = np.array([1.0, 10.0, 5.0, 20.0])                   # rises, turns back, rises again
    assert invert(du, dc, 7.0) < 2.0                         # before the turn, not at 4 < du < 8
    assert invert(du, dc, 30.0) is None and invert(du, dc, 0.5) is None
    assert invert(du, dc, 10.0) == 2.0


def test_common_targets_stop_at_the_smallest_family_maximum():
    ladders = {"a": ([1, 2], [0.01, 50.0]), "b": ([1, 2], [0.02, 8.0])}
    t = common_targets(ladders, 5, 0.1)
    assert t[0] == pytest.approx(0.1) and t[-1] == pytest.approx(8.0) and len(t) == 5
    assert np.allclose(np.diff(np.log(t)), np.log(t[1] / t[0]))           # log-spaced
    with pytest.raises(ValueError):
        common_targets(ladders, 5, 10.0)
