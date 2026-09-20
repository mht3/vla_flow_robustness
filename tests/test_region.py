import numpy as np
import pytest

from vla_flow_robustness.robustness_bound.region import (
    clean_region,
    residual_envelope_bound,
    tolerance_rank,
    wasserstein_mass_bound,
)


def test_tolerance_rank_of_the_paper():
    assert tolerance_rank(2048, 0.1, 0.003) == 1881
    assert tolerance_rank(2048, 0.1, 0.01 / 3) == 1880            # the scratch run: 99.7% split over 3 regions


def test_clean_region_is_an_order_statistic():
    calib = np.random.default_rng(0).normal(size=(200, 5))
    region = clean_region(calib, coverage=0.8, alpha=0.05)
    k = tolerance_rank(100, 0.2, 0.05)
    dist = np.sort(np.linalg.norm(calib[100:] - calib[:100].mean(0), axis=1))
    assert region["k"] == k and region["R"] == dist[k - 1]
    assert np.allclose(region["a_bar"], calib[:100].mean(0))


def test_wasserstein_bound_charges_the_squared_distance():
    """Every clean draw at margin m = 0.5 inside A and B = 0.1: the bound is 1 - B^2 / m^2 = 0.96."""
    r = np.full(400, 0.5)
    assert wasserstein_mass_bound(r, R=1.0, B=0.1) == pytest.approx(0.96, abs=1e-3)


def test_wasserstein_bound_is_the_maximum_over_eps():
    r = np.random.default_rng(2).uniform(0, 1.2, size=300)
    eps = np.linspace(1e-6, 1.0, 200_001)
    grid = np.max(np.searchsorted(np.sort(r), 1.0 - eps, side="right") / len(r) - 0.05**2 / eps**2)
    exact = wasserstein_mass_bound(r, R=1.0, B=0.05)
    assert grid <= exact < grid + 1e-3


def test_residual_envelope_bound():
    """Predictions at distances 0.2 and 0.6 of the center: an envelope b_N = 0.5 keeps only the first half inside."""
    a_hat = np.repeat([[0.2, 0.0], [0.0, 0.6]], 50, axis=0)
    assert residual_envelope_bound(a_hat, np.zeros(2), R=1.0) == 1.0
    assert residual_envelope_bound(a_hat, np.zeros(2), R=1.0, b_N=0.5, beta=0.1) == pytest.approx(0.4)
