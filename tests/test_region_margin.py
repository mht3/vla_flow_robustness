"""The kernel density's grid margin is a lower bound on the distance to leaving the set (Theorem 2 needs one)."""

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree

from vla_flow_robustness.robustness_bound.region import fit_kde, kde_margin, level, nll


def test_grid_margin_charges_the_rounding_to_the_nearest_node():
    """A slab {x <= 5.0001} on a grid coarse in x (spacing 1) and fine in y, z (0.05), so a cell diagonal is ~1:
    at x = 3.49 the nearest node is x = 3, three cells from the first outside node, and the true margin is 1.5101.
    The distance transform less one diagonal alone would claim ~2.0; the point's distance to its node (0.49) has to
    come off as well."""
    axes = [np.arange(11.0), np.arange(0, 4.0001, 0.05), np.arange(0, 4.0001, 0.05)]
    grid_f = np.broadcast_to(axes[0][:, None, None], [len(a) for a in axes]).copy()
    dens = {"kind": "kde", "axes": axes, "spacing": np.array([1.0, 0.05, 0.05]), "grid_f": grid_f,
            "interp": RegularGridInterpolator(axes, grid_f, bounds_error=False, fill_value=np.inf)}
    d = kde_margin(dens, 5.0001, np.array([[3.49, 2.0, 2.0]]))[0]
    assert 0 < d <= 5.0001 - 3.49


def test_grid_margin_never_exceeds_the_distance_to_a_densely_sampled_outside():
    rng = np.random.default_rng(0)
    dens = fit_kde(rng.normal(size=(3000, 3)) * (1.0, 0.6, 0.4), cells=48)
    c = level(dens, rng.normal(size=(3000, 3)) * (1.0, 0.6, 0.4), 0.9)
    lo = np.array([ax[0] for ax in dens["axes"]])
    hi = np.array([ax[-1] for ax in dens["axes"]])
    probe = lo + (hi - lo) * rng.random((400_000, 3))
    outside = probe[nll(dens, probe) > c]
    a = lo + (hi - lo) * rng.random((20_000, 3))
    a = a[nll(dens, a) <= c]
    d = kde_margin(dens, c, a)
    assert np.all(d <= cKDTree(outside).query(a)[0] + 1e-9)     # sampled outside points: >= the true margin
    assert np.mean(d > 0) > 0.3                                    # and not trivially zero
