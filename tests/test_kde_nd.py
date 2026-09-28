"""robustness_bound.region's exact n-dimensional kernel estimate: its value, gradient and margin lower bound."""

import numpy as np
from vla_flow_robustness.robustness_bound.region import fit_kde_nd, kde_nd_margin, kde_nd_terms, nll


def samples(seed=0, n=400, d=5):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, d)) * np.array([3.0, 2.0, 1.0, 0.7, 0.5])[:d]
    return x - x.mean(0)


def test_value_is_the_product_kernel_estimate():
    """f = -log of the mean over samples of the product Gaussian kernel with Scott's per-axis bandwidth."""
    x, q = samples(), samples(1, n=50)
    dens = fit_kde_nd(x)
    h = x.shape[0] ** (-1 / (x.shape[1] + 4)) * x.std(0, ddof=1)
    k = np.exp(-0.5 * (((q[:, None] - x[None]) / h) ** 2).sum(-1)) / np.prod(np.sqrt(2 * np.pi) * h)
    assert np.allclose(dens["h"], h) and np.allclose(nll(dens, q), -np.log(k.mean(1)), rtol=1e-10)


def test_gradient_is_the_finite_difference():
    x, q = samples(), samples(2, n=20)
    dens = fit_kde_nd(x)
    f, g = kde_nd_terms(dens, q, grad=True)
    eps = 1e-6
    fd = np.stack([(kde_nd_terms(dens, q + eps * e) - kde_nd_terms(dens, q - eps * e)) / (2 * eps)
                   for e in np.eye(q.shape[1])], 1)
    assert np.allclose(g, fd, rtol=1e-5, atol=1e-7)


def test_margin_ball_stays_inside():
    """No point within the certified margin of an inside point is outside the set (random directions)."""
    x, q = samples(), samples(3, n=200) * 0.6
    dens = fit_kde_nd(x)
    c = float(np.quantile(nll(dens, samples(4)), 0.9))
    d = kde_nd_margin(dens, c, q)
    assert np.all(d >= 0) and np.any(d > 0)
    rng = np.random.default_rng(5)
    for _ in range(20):
        u = rng.standard_normal(q.shape)
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        assert np.all(nll(dens, q + 0.999 * d[:, None] * u)[d > 0] <= c + 1e-9)
