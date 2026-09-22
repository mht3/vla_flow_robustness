"""The numpy diagnostics of robustness_bound/flow_deviation on inputs whose answers are known by hand."""

import numpy as np
import pytest

from vla_flow_robustness.robustness_bound.flow_deviation import (
    n_eff,
    prediction_error,
    residual_channels,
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


def test_residual_channels_splits_the_total_displacement_exactly():
    rng = np.random.default_rng(1)
    delta, h1, h2 = (rng.normal(size=(4, 32, 7)) for _ in range(3))
    for k, row in enumerate(residual_channels(delta, h1, h2)):
        assert rms((delta[k] - h1[k]) - ((h2[k] - h1[k]) + (delta[k] - h2[k]))) == pytest.approx(0.0, abs=1e-12)
        assert row["total"] == pytest.approx(rms(delta[k] - h1[k]))


def test_residual_channels_reports_an_exact_zero_state_channel_at_the_first_step():
    """delta_0 = 0 leaves no state displacement to curve, so e^zz_0 = e^zc_0 = 0 and k <= 1 must read zero."""
    rng = np.random.default_rng(2)
    delta, h1, h2 = (rng.normal(size=(3, 8, 7)) for _ in range(3))
    rows = residual_channels(delta, h1, h2)
    assert rows[0]["state_pair"] == 0.0 and rows[1]["state_pair"] == 0.0
    assert rows[2]["state_pair"] > 0.0


def test_n_eff_of_an_exactly_zero_term_is_nan_rather_than_a_divide_by_zero():
    """e^zz and e^zc are structurally zero at the first flow step, so their n_eff is undefined, not infinite."""
    assert np.isnan(n_eff(np.zeros((32, 7))))


def test_residual_channels_telescope_on_a_nonlinear_flow():
    """Rows 0, 1, 2 and the measured deviation of a small nonlinear Euler flow, built from their definitions: the
    channel differences must add back to the residual of the a-priori row, exactly, at every step."""
    rng = np.random.default_rng(7)
    N, draws, d, m, dt = 5, 6, 4, 3, 0.2
    A, C = 0.4 * rng.normal(size=(d, d)), rng.normal(size=(d, m))
    c, dc = rng.normal(size=m), 0.3 * rng.normal(size=m)
    dc_hat = dc + 0.05 * rng.normal(size=m)                                  # a linearized, slightly wrong Delta c

    def v(z, ctx):
        return np.tanh(z @ A.T) + np.sin(ctx @ C.T)

    def jz(z):                                                               # dv/dz at (z, c), applied to rows
        return lambda x: ((1 - np.tanh(z @ A.T) ** 2)[:, :, None] * A[None]) @ x[:, :, None]

    z = [rng.normal(size=(draws, d))]
    zp, rows = [z[0]], {r: [np.zeros((draws, d))] for r in "012"}
    jc = np.cos(c @ C.T)[None, :] * (C @ np.eye(m)).T                         # dv/dc at c, [m, d]
    for _ in range(N):
        zk, zpk = z[-1], zp[-1]
        phi = dt * (v(zk, c + dc) - v(zk, c))
        lin = lambda x, zk=zk: x + dt * jz(zk)(x)[:, :, 0]                   # noqa: E731  J^z_k x
        rows["0"].append(lin(rows["0"][-1]) + dt * (dc_hat @ jc))
        rows["1"].append(lin(rows["1"][-1]) + dt * (dc @ jc))
        rows["2"].append(lin(rows["2"][-1]) + phi)
        z.append(zk + dt * v(zk, c))
        zp.append(zpk + dt * v(zpk, c + dc))
    delta = np.array(zp) - np.array(z)
    r0, r1, r2 = (np.array(rows[r]) for r in "012")
    for k, row in enumerate(residual_channels(delta, r1, r2, r0)):
        parts = (r1[k] - r0[k]) + (r2[k] - r1[k]) + (delta[k] - r2[k])
        assert np.allclose(parts, delta[k] - r0[k], atol=1e-14)
        assert row["total"] == pytest.approx(rms(delta[k] - r0[k]))
        assert row["vlm_linearization"] == pytest.approx(rms(r1[k] - r0[k]))
    assert "vlm_linearization" not in residual_channels(delta, r1, r2)[0]    # without row 0 the channel is absent
