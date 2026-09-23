"""The clean action region A_c = {f <= c} of a Gaussian -log p, its exact margins and Theorem 2 (eqs. 53, 60)."""

import numpy as np
import pytest
from scipy.optimize import minimize

from vla_flow_robustness.robustness_bound.region import (
    budget,
    fit_density,
    level,
    margin,
    markov_mass_bound,
    mass_bound,
    nll,
    outside_mass,
    transport_curve,
)


def test_mass_bound_equals_fractional_knapsack_by_duality():
    rng = np.random.default_rng(0)
    for _ in range(20):
        d = rng.uniform(0, 2, 37) * (rng.uniform(size=37) > 0.2)      # some margins exactly 0 (samples outside A)
        d[:3] = d[3]                                                 # ties among the breakpoints
        for B in (0.0, 1e-3, 0.3, 1.0, 5.0):
            assert mass_bound(d, B) == pytest.approx(1 - outside_mass(transport_curve(d), B), abs=1e-12)


def test_mass_bound_limits_and_vectorisation():
    d = np.array([0.0, 0.5, 1.0, 2.0])
    assert mass_bound(d, 0.0) == pytest.approx(0.75)        # B = 0: everything with d > 0 stays inside
    assert mass_bound(d, 10.0) == 0.0                         # the budget moves everything out
    assert mass_bound(np.zeros(5), 0.0) == 0.0
    b = mass_bound(d, np.array([0.0, 0.4, 10.0]))
    assert b.shape == (3,) and b[0] == pytest.approx(0.75) and b[2] == 0.0 and 0 < b[1] < 0.75
    assert np.all(np.diff(mass_bound(d, np.linspace(0, 3, 50))) <= 1e-12)     # nonincreasing in B


def test_margin_is_the_exact_distance_to_the_ellipsoid():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(3, 3))
    dens = fit_density(rng.multivariate_normal(np.zeros(3), A @ A.T + 0.1 * np.eye(3), 4000))
    c = 1.5
    pts = rng.multivariate_normal(dens["mu"], dens["cov"], 30)
    inside = nll(dens, pts) <= c
    assert inside.any() and (~inside).any()
    got = margin(dens, c, pts)
    assert np.all(got[~inside] == 0)
    for a, dist in zip(pts[inside], got[inside], strict=True):
        best = np.inf                                   # brute force: the nearest point of the boundary f = c
        for _ in range(20):
            res = minimize(lambda x, a=a: np.sum((x - a) ** 2), a + rng.normal(size=3), method="SLSQP",
                           constraints={"type": "eq", "fun": lambda x: nll(dens, x[None])[0] - c})
            if res.success:
                best = min(best, np.sqrt(res.fun))
        assert dist == pytest.approx(best, rel=1e-4, abs=1e-6)
        assert dist <= best * (1 + 1e-6)                # a margin is never above the true distance


def test_ball_special_case_is_radius_minus_distance():
    dens = fit_density(np.random.default_rng(2).normal(size=(50000, 2)))
    dens.update(mu=np.zeros(2), cov=np.eye(2), evals=np.ones(2), evecs=np.eye(2))
    c = 0.5 * 3.0**2                                    # f <= c  <=>  ||a|| <= 3
    a = np.array([[1.0, 0.0], [0.0, 2.5], [4.0, 0.0], [0.0, 0.0]])
    assert margin(dens, c, a) == pytest.approx([2.0, 0.5, 0.0, 3.0])


def test_levels_nest_and_cover_their_quantile():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(3000, 5)) @ rng.normal(size=(5, 5))
    dens = fit_density(x[:1500])
    assert 0 <= dens["shrinkage"] <= 1 and np.all(dens["evals"] > 0)
    cs = [level(dens, x[1500:], q) for q in (0.7, 0.8, 0.95)]
    assert cs[0] < cs[1] < cs[2]
    f = nll(dens, x[1500:])
    for c, q in zip(cs, (0.7, 0.8, 0.95), strict=True):
        assert np.mean(f <= c) == pytest.approx(q, abs=1e-3)


def test_theorem1_never_below_markov_and_budget_inverts_it():
    rng = np.random.default_rng(4)
    d = rng.uniform(0, 1, 200)
    B = np.logspace(-3, 0.5, 50)
    assert np.all(mass_bound(d, B) + 1e-12 >= markov_mass_bound(d, B))
    for q in (0.5, 0.8):
        assert mass_bound(d, budget(d, q)) == pytest.approx(q, abs=1e-9)


def test_mass_bound_at_a_non_finite_budget():
    """An absent budget reaches mass_bound as NaN and a diverged envelope as inf. inf is a true, vacuous bound;
    NaN is no bound at all, and neither is JSON, so collect_figure_data must map them to null."""
    d = np.array([0.0, 0.5, 1.0])
    assert mass_bound(d, np.inf) == 0.0
    assert np.isnan(mass_bound(d, np.nan))
