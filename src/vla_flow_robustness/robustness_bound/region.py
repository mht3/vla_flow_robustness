"""Probability mass of a clean action region under the perturbed distribution Q (Section 3.4 of the paper).

The region is a sublevel set A_τ = {a : f(a) <= c} of f(a) = -log p(a), a highest-density region of the clean
action distribution (Hyndman 1996). Two densities p are available on the executed chunk's coordinates (or on its
leading principal components, collect_figure_data.regions_from):

    fit_kde       a Gaussian kernel density estimate of the clean calibration draws (Scott's bandwidth): the
                  sublevel sets are level sets of the data itself, of any shape, and the margin d(a) is the distance
                  to the boundary of the set, read from a Euclidean distance transform of the set rasterised on a
                  fine grid (a lower bound, one grid diagonal short, which the paper allows); two dimensions exactly,
                  three by binning onto a 128^3 grid and smoothing with the (separable, since the components are
                  uncorrelated) kernel, f then interpolated on the grid for points too;
    fit_density   a Gaussian (Ledoit-Wolf shrunk covariance): f is the Mahalanobis half-square, A_τ an ellipsoid, and
                  d(a) the exact distance to it.

c is the empirical `coverage` quantile of f on held-out clean draws, so P(A_τ) ~ coverage, and the sets of
increasing coverage nest.

Theorem 2 (probability bound from a Wasserstein-2 budget): if W2(P, Q) <= B then

    Q(A_τ) >= sup_{lambda >= 0} { E_{a ~ P}[ min{1, lambda d(a)^2} ] - lambda B^2 },
    d(a) = inf_{a' not in A_τ} ||a - a'||_2   (0 outside A_τ),

the worst case over the W2 ball (Blanchet & Murthy 2017). With M clean samples the expectation is the mean of eq. 60.
The objective is concave and piecewise linear in lambda, with kinks at lambda = 1 / d_i^2 and slope -B^2 past the
last one, so the sup is attained at lambda = 0 or at a kink, and mass_bound evaluates every kink exactly. At B = 0
the sup is the fraction of samples with d_i > 0, reached at the kink of the smallest positive margin. Any lower
bound on d(a) gives a weaker but valid result (the paper); margin() uses one wherever the exact distance is not
certified.

The fractional-knapsack form 1 - m_out(B) (Chen, Kuhn & Wiesemann 2022) is the LP dual of the same problem and is
equal to Theorem 2 by strong duality; transport_curve and outside_mass keep it for that test and for budget(), the
largest B under which a coverage is still certified. markov_mass_bound is the Wasserstein-Markov bound Theorem 2
improves on, kept for its test only. Neither is drawn in the paper.
"""

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.stats import beta as beta_dist
from scipy.stats import gaussian_kde


def ledoit_wolf(x):
    """(Sigma, s): the shrunk covariance (1 - s) S + s (tr S / d) I of Ledoit & Wolf (2004) with its closed-form
    shrinkage s in [0, 1]; S is the maximum-likelihood covariance."""
    x = np.asarray(x, dtype=np.float64)
    n, d = x.shape
    xc = x - x.mean(0)
    S = xc.T @ xc / n
    mu = np.trace(S) / d
    delta = np.sum((S - mu * np.eye(d)) ** 2)
    beta = float(sum(np.sum((np.outer(r, r) - S) ** 2) for r in xc) / n**2)
    s = 0.0 if delta == 0 else float(min(beta / delta, 1.0))
    return (1 - s) * S + s * mu * np.eye(d), s


def fit_density(samples):
    """The Gaussian density of the clean action chunks: mean, shrunk covariance and its eigendecomposition
    (evals ascending, evecs as columns)."""
    cov, s = ledoit_wolf(samples)
    evals, evecs = np.linalg.eigh(cov)
    if evals[0] <= 0:
        raise ValueError("the covariance is singular even after shrinkage")
    return {"kind": "gaussian", "mu": np.asarray(samples, dtype=np.float64).mean(0), "cov": cov, "evals": evals,
            "evecs": evecs, "shrinkage": s}


def fit_kde(samples, cells=None, pad=0.15):
    """A Gaussian kernel density estimate of clean samples in two or three dimensions (Scott's bandwidth), with
    f = -log p rasterised on a grid that covers the samples with a `pad` fraction of margin on each side (600 cells
    per axis in two dimensions, evaluated exactly; 128 in three, by binning the samples and smoothing the histogram
    with the kernel, which is separable because principal components are uncorrelated). The grid is what the
    sublevel sets are drawn from and their margins measured on; in three dimensions points are evaluated on it too,
    by interpolation, so points and grid use one function."""
    y = np.asarray(samples, dtype=np.float64)
    n, d = y.shape
    if d not in (2, 3):
        raise ValueError("the kernel density is two- or three-dimensional; use fit_density for more components")
    cells = cells or (600 if d == 2 else 128)
    lo, hi = y.min(0), y.max(0)
    lo, hi = lo - pad * (hi - lo), hi + pad * (hi - lo)
    axes = [np.linspace(lo[i], hi[i], cells) for i in range(d)]
    spacing = np.array([a[1] - a[0] for a in axes])
    out = {"kind": "kde", "mu": y.mean(0), "cov": np.cov(y.T), "axes": axes, "spacing": spacing}
    if d == 2:
        kde = gaussian_kde(y.T)
        X, Y = np.meshgrid(*axes, indexing="ij")
        f = -kde.logpdf(np.stack([X.ravel(), Y.ravel()])).reshape(cells, cells)
        out.update(kde=kde, bandwidth=float(kde.factor))
    else:
        factor = n ** (-1.0 / (d + 4))                          # Scott's rule
        edges = [np.concatenate([a - s / 2, [a[-1] + s / 2]]) for a, s in zip(axes, spacing, strict=True)]
        hist, _ = np.histogramdd(y, bins=edges)
        dens = gaussian_filter(hist, sigma=factor * y.std(0) / spacing, mode="constant") / (n * np.prod(spacing))
        f = -np.log(np.maximum(dens, 1e-300))
        out.update(bandwidth=float(factor), interp=RegularGridInterpolator(axes, f, bounds_error=False,
                                                                           fill_value=np.inf))
    out["grid_f"] = f
    return out


def fit_kde_nd(samples):
    """A Gaussian kernel density estimate in any dimension, evaluated EXACTLY (no grid), for regions on more principal
    components than a grid can hold. Scott's bandwidth on the sample covariance, which is diagonal for principal-
    component scores: the kernel is H = diag(h_j^2), h_j = n^(-1/(d+4)) sd_j. f = -log p is then one-sidedly smooth,
    grad^2 f = H^-1 - Cov_w(H^-1 (x - x_i)) <= H^-1 (the kernel's own curvature less a covariance, w the posterior
    weights of the kernels at x), which kde_nd_margin turns into a closed-form lower bound on the margin."""
    x = np.asarray(samples, dtype=np.float64)
    n, d = x.shape
    h = n ** (-1.0 / (d + 4)) * x.std(0, ddof=1)
    return {"kind": "kde_nd", "samples": x, "h": h, "mu": x.mean(0), "cov": np.cov(x.T),
            "const": float(np.log(n) + np.log(h).sum() + 0.5 * d * np.log(2 * np.pi))}


def kde_nd_terms(density, a, chunk=256, grad=False):
    """f(a) = -log p(a) [M] of the exact n-dimensional kernel estimate, and with `grad` its gradient
    H^-1 (a - sum_i w_i x_i) [M, d] (w the posterior weights of the kernels at a)."""
    a = np.atleast_2d(np.asarray(a, dtype=np.float64))
    x, h = density["samples"], density["h"]
    f, g = np.empty(len(a)), np.empty(a.shape) if grad else None
    for s in range(0, len(a), chunk):
        z = (a[s:s + chunk, None, :] - x[None]) / h                          # [m, n, d]
        e = -0.5 * np.einsum("mnd,mnd->mn", z, z)
        top = e.max(1, keepdims=True)
        w = np.exp(e - top)
        tot = w.sum(1, keepdims=True)
        f[s:s + chunk] = density["const"] - (top[:, 0] + np.log(tot[:, 0]))
        if grad:
            g[s:s + chunk] = (a[s:s + chunk] - (w / tot) @ x) / h**2
    return (f, g) if grad else f


def kde_nd_margin(density, c, a):
    """A lower bound on d(a) for the exact n-dimensional kernel estimate, [M]: from grad^2 f <= H^-1,
    f(a + u) <= f(a) + ||grad f(a)|| rho + rho^2 / (2 h_min^2) for every ||u|| <= rho, so the ball of radius
    rho* = h_min^2 (-g + (g^2 + 2 (c - f(a)) / h_min^2)^(1/2)), g = ||grad f(a)||, lies inside {f <= c}: d(a) >= rho*.
    Exact f, no grid; 0 for a outside."""
    f, grad = kde_nd_terms(density, a, grad=True)
    g = np.linalg.norm(grad, axis=1)
    h2 = float(density["h"].min()) ** 2
    slack = np.maximum(c - f, 0.0)
    return np.where(f <= c, h2 * (-g + np.sqrt(g**2 + 2 * slack / h2)), 0.0)


def kde_nd_shadow(density, axis_0, axis_1, pair=(0, 1), top=32, iters=15):
    """For drawing: min over the other coordinates of f on the grid axis_0 x axis_1 of the components `pair`, the
    2-D projection ("shadow") of every sublevel set. At each node the other coordinates start at the best of the
    `top` samples nearest in the plane and climb p by mean-shift (which never lowers a Gaussian mixture), so the
    value is an upper estimate of the min and the drawn shadow lies inside the true one. [len(axis_0), len(axis_1)]."""
    x, h = density["samples"], density["h"]
    a, b = pair
    other = [j for j in range(x.shape[1]) if j not in pair]
    X, Y = np.meshgrid(axis_0, axis_1, indexing="ij")
    nodes = np.stack([X.ravel(), Y.ravel()], 1)
    plane = -0.5 * (((nodes[:, None, 0] - x[None, :, a]) / h[a]) ** 2 + ((nodes[:, None, 1] - x[None, :, b]) / h[b]) ** 2)
    near = np.argsort(-plane, axis=1)[:, :top]                               # [nodes, top]
    best = np.full(len(nodes), np.inf)
    pts = np.empty((len(nodes), x.shape[1]))
    for j in range(top):
        cand = np.empty((len(nodes), x.shape[1]))
        cand[:, a], cand[:, b] = nodes[:, 0], nodes[:, 1]
        cand[:, other] = x[near[:, j]][:, other]
        f = kde_nd_terms(density, cand)
        up = f < best
        best[up], pts[up] = f[up], cand[up]
    for _ in range(iters):                                                   # mean-shift in the other coordinates
        for s in range(0, len(pts), 256):
            z = (pts[s:s + 256, None, :] - x[None]) / h
            e = -0.5 * np.einsum("mnd,mnd->mn", z, z)
            w = np.exp(e - e.max(1, keepdims=True))
            pts[s:s + 256, other] = (w / w.sum(1, keepdims=True)) @ x[:, other]
    return np.minimum(best, kde_nd_terms(density, pts)).reshape(X.shape)


def whitened(density, a):
    """y = V^T (a - mu): the centred points in the eigenbasis of Sigma, [M, d]."""
    return (np.atleast_2d(np.asarray(a, dtype=np.float64)) - density["mu"]) @ density["evecs"]


def nll(density, a):
    """f(a) = -log p(a), [M]: the kernel estimate's value, or for the Gaussian 1/2 (a - mu)^T Sigma^{-1} (a - mu)
    (its negative log density up to a constant the level absorbs)."""
    if density["kind"] == "kde_nd":
        return kde_nd_terms(density, a)
    if density["kind"] == "kde":
        a = np.atleast_2d(np.asarray(a, dtype=np.float64))
        return density["interp"](a) if "interp" in density else -density["kde"].logpdf(a.T)
    y = whitened(density, a)
    return 0.5 * np.sum(y**2 / density["evals"], axis=1)


def level(density, held_out, coverage):
    """c such that at least a `coverage` fraction of the held-out clean draws satisfies f <= c."""
    return float(np.quantile(nll(density, held_out), coverage, method="higher"))


def margin(density, c, a, iters=200):
    """d(a): the Euclidean distance from a to the boundary {f = c} for a inside A_τ, 0 outside, [M].

    For the kernel density the set is rasterised on its grid and the distance to the nearest cell outside it read
    from a Euclidean distance transform, less one cell diagonal (the boundary may lie anywhere in the cells the
    transform treats as whole): a lower bound on d(a), as the theorem allows, and exact to the grid. A sample the
    grid does not cover is outside.

    For the Gaussian, in the eigenbasis (y, lambda_j) the boundary is sum_j y_j^2 / lambda_j = rho^2 := 2c. The nearest boundary point
    of an interior y is y~_j = y_j lambda_j / (lambda_j + t) with t the root in (-lambda_min, 0] of
    g(t) = sum_j y_j^2 lambda_j / (lambda_j + t)^2 - rho^2, which is decreasing there (bisection). If the root is not
    certified on the boundary (a y_j = 0 along the smallest eigen-direction keeps g bounded at -lambda_min), the lower
    bound sqrt(lambda_min) (rho - r), r the Mahalanobis radius of a, is used instead, as the theorem allows.
    """
    if density["kind"] == "kde_nd":
        return kde_nd_margin(density, c, a)
    if density["kind"] == "kde":
        return kde_margin(density, c, a)
    y = whitened(density, a)
    lam = density["evals"]
    rho2 = 2.0 * c
    r2 = np.sum(y**2 / lam, axis=1)
    inside = r2 <= rho2
    out = np.zeros(len(y))
    if not inside.any():
        return out
    yi = y[inside]
    lo = np.full(len(yi), -lam[0] * (1 - 1e-12))
    hi = np.zeros(len(yi))
    for _ in range(iters):
        t = 0.5 * (lo + hi)
        g = np.sum(yi**2 * lam / (lam + t[:, None]) ** 2, axis=1) - rho2
        hi = np.where(g < 0, t, hi)               # g decreasing: g(t) < 0 puts the root left of t
        lo = np.where(g >= 0, t, lo)
    t = 0.5 * (lo + hi)
    y_b = yi * lam / (lam + t[:, None])
    on_boundary = np.abs(np.sum(y_b**2 / lam, axis=1) - rho2) <= 1e-6 * rho2
    exact = np.linalg.norm(y_b - yi, axis=1)
    fallback = np.sqrt(lam[0]) * (np.sqrt(rho2) - np.sqrt(r2[inside]))
    out[inside] = np.where(on_boundary, exact, fallback)
    return out


def kde_margin(density, c, a):
    """The kernel density's margins: the distance transform of {f <= c} on the grid, read at each point's nearest
    node, less the point's distance to that node and one cell diagonal; 0 for points outside the set (by the exact f)
    or the grid.

    A lower bound on d(a): f is interpolated linearly in each cell, so a point with f > c has a cell corner with
    f > c, one diagonal away at most; the node's distance to the nearest outside node, less the point's distance to
    the node, bounds the point's distance to that corner from below."""
    a = np.atleast_2d(np.asarray(a, dtype=np.float64))
    inside_grid = density["grid_f"] <= c
    edt = distance_transform_edt(inside_grid, sampling=density["spacing"])
    sp = density["spacing"]
    idx = [np.rint((a[:, k] - ax[0]) / sp[k]).astype(int) for k, ax in enumerate(density["axes"])]
    covered = np.all([(i >= 0) & (i < len(ax)) for i, ax in zip(idx, density["axes"], strict=True)], axis=0)
    d = np.zeros(len(a))
    nodes = np.stack([ax[i[covered]] for ax, i in zip(density["axes"], idx, strict=True)], axis=1)
    d[covered] = (edt[tuple(i[covered] for i in idx)] - np.linalg.norm(a[covered] - nodes, axis=1)
                  - float(np.sqrt(np.sum(sp**2))))
    d = np.maximum(d, 0.0)
    d[nll(density, a) > c] = 0.0
    return d


def mass_bound(d, B):
    """Theorem 2 at one budget B or an array of them: the exact maximum over lambda in {0} u {1 / d_i^2 : d_i > 0} of
    (1/M) sum_i min{1, lambda d_i^2} - lambda B^2 on the sample margins d."""
    d2 = np.square(np.asarray(d, dtype=np.float64))
    M = len(d2)
    kinks = np.unique(d2[d2 > 0])                             # the distinct positive squared margins
    B2 = np.square(np.asarray(B, dtype=np.float64))
    if M == 0 or len(kinks) == 0:
        return np.zeros_like(B2) if B2.ndim else 0.0
    ordered = np.sort(d2)
    below = np.searchsorted(ordered, kinks, side="left")      # how many d_i^2 are strictly smaller than the kink
    partial = np.concatenate([[0.0], np.cumsum(ordered)])[below]      # their sum: they count d_i^2 / kink each
    at_kinks = ((M - below) + partial / kinks) / M - B2[..., None] / kinks
    best = np.maximum(at_kinks.max(-1), 0.0)                   # lambda = 0 gives 0
    return float(best) if B2.ndim == 0 else best


def transport_curve(d):
    """theta(j), j = 0..M: the cheapest squared transport cost of moving j of the M clean samples out of A_τ, from
    their sorted margins (a sample outside A_τ has margin 0 and leaves for free)."""
    d = np.sort(np.asarray(d, dtype=np.float64))
    if not np.all(np.isfinite(d)):
        raise ValueError("a non-finite margin would be read as a sample infinitely deep inside A")
    return np.concatenate([[0.0], np.cumsum(d**2) / len(d)])


def outside_mass(theta, B):
    """m_out(B) = theta^{-1}(B^2) / M: the fractional knapsack, the LP dual of Theorem 2 (equal by strong duality)."""
    t = np.square(np.asarray(B, dtype=np.float64))
    M = len(theta) - 1
    j = np.searchsorted(theta, t, side="right") - 1            # the largest j with theta(j) <= t
    nxt = np.minimum(j + 1, M)
    step = theta[nxt] - theta[j]
    part = np.divide(t - theta[j], step, out=np.zeros_like(t), where=step > 0)
    return np.where(j >= M, 1.0, (j + part) / M)


def budget(d, coverage):
    """B_max(q): the largest budget under which Theorem 2 still gives Q(A_τ) >= q (0 if not even B = 0 does)."""
    theta = transport_curve(d)
    M = len(theta) - 1
    b = np.sqrt(np.interp((1.0 - np.asarray(coverage, dtype=np.float64)) * M, np.arange(M + 1), theta))
    return float(b) if np.ndim(coverage) == 0 else b


def markov_mass_bound(d, B):
    """The Wasserstein-Markov bound max_eps [P(A_-eps) - B^2 / eps^2] on the same margins, never above Theorem 2: it
    charges every sample deeper than eps the depth eps, where Theorem 2 charges each its own margin."""
    d = np.asarray(d, dtype=np.float64)
    depth = np.sort(d)[::-1]
    depth = depth[depth > 0]
    B = np.asarray(B, dtype=np.float64)
    if len(depth) == 0:
        return np.zeros_like(B) if B.ndim else 0.0
    inside = np.arange(1, len(depth) + 1) / len(d)             # P-hat(A_-eps) at eps = the i-th deepest margin
    bound = (inside[:, None] - np.square(B).reshape(1, -1) / depth[:, None] ** 2).max(0, initial=0.0)
    bound = np.maximum(bound, 0.0)
    return float(bound[0]) if B.ndim == 0 else bound


def cp_lower(x, n, alpha):
    """One-sided (1 - alpha) Clopper-Pearson lower bound on a proportion from x successes in n trials."""
    return 0.0 if x == 0 else float(beta_dist.ppf(alpha, x, n - x + 1))
