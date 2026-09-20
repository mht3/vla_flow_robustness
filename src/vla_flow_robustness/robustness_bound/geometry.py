"""Shape of the shift between shared-noise clouds, and the velocity field on the clean cloud's principal plane."""

import numpy as np

from .transport import ACTION_DIM, N_EXEC


def pca_axes(a, k=2):
    """Mean, the first k principal axes (rows) and the explained-variance fractions of a cloud."""
    mu = a.mean(0)
    _, s, vt = np.linalg.svd(a - mu, full_matrices=False)
    return mu, vt[:k], s**2 / np.sum(s**2)


def project(a, mu, comps):
    return (a - mu) @ comps.T


class Whitener:
    """Coordinates on the clean cloud's PC1 and PC2, in units of its standard deviation along each."""

    def __init__(self, clean, k=2):
        self.mu, self.comps, _ = pca_axes(clean, k)
        pcs = project(clean, self.mu, self.comps)
        self.center, self.sd = pcs.mean(0), pcs.std(0)

    def __call__(self, a):
        return (project(a, self.mu, self.comps) - self.center) / self.sd


def common_translation(a, a_prime, seed=0):
    """RMS displacement and the share of it that is one common translation.

    The translation t is the mean displacement over a random half of the pairs; both numbers are scored on the
    other half.
    """
    idx = np.random.default_rng(seed).permutation(len(a))
    train, test = idx[: len(a) // 2], idx[len(a) // 2 :]
    t = (a_prime[train] - a[train]).mean(0)
    disp = float(np.sqrt(((a_prime[test] - a[test]) ** 2).sum(1).mean()))
    return disp, float(np.linalg.norm(t) / disp)


def exec_plane_box(clean, perturbed, pad=0.3, max_points=1600):
    """Grid on the plane of the clean executed chunk's PC1 x PC2, covering every cloud given.

    `clean` and each entry of `perturbed` are final clouds over the flat chunk [n, 50 * 7]; the plane lives in the
    executed coordinates, the rest held at the clean centroid. Spacing is 0.3 sd of PC1 unless that needs more
    than max_points points. Returns (basis dict, grid points [na * nb, D]).
    """
    D, n_exec = clean.shape[1], N_EXEC * ACTION_DIM
    _, comps, _ = pca_axes(clean[:, :n_exec], 2)
    u1, u2 = np.zeros(D), np.zeros(D)
    u1[:n_exec], u2[:n_exec] = comps[0], comps[1]
    mu = clean.mean(0)
    ab = np.concatenate([np.stack([(c - mu) @ u1, (c - mu) @ u2], 1) for c in [clean, *perturbed]])
    lo, hi = ab.min(0) - pad, ab.max(0) + pad
    sd1 = float(((clean - mu) @ u1).std())
    spacing = max(0.3 * sd1, float(np.sqrt(np.prod(hi - lo) / max_points)))
    na, nb = (int(np.ceil((hi - lo)[i] / spacing)) + 1 for i in range(2))
    A, B = np.meshgrid(np.linspace(lo[0], hi[0], na), np.linspace(lo[1], hi[1], nb), indexing="xy")
    a, b = A.ravel(), B.ravel()
    points = mu[None, :] + a[:, None] * u1[None, :] + b[:, None] * u2[None, :]
    basis = dict(mu=mu, u1=u1, u2=u2, a=a, b=b, na=na, nb=nb, lo=lo, hi=hi, sd1=sd1, spacing=spacing)
    return basis, points


def field_change(v, v_prime, n_exec=N_EXEC * ACTION_DIM):
    """|v' - v| / |v| on the executed coordinates, pointwise [K, points], and its RMS form per step [K]."""
    d = (v_prime - v)[..., :n_exec]
    speed = v[..., :n_exec]
    rel = np.linalg.norm(d, axis=-1) / (np.linalg.norm(speed, axis=-1) + 1e-9)
    rel_rms = np.sqrt(np.mean(np.sum(d**2, -1), -1)) / np.sqrt(np.mean(np.sum(speed**2, -1), -1))
    return rel, rel_rms


def radius(a):
    """Mean distance of a cloud's draws from its center."""
    return float(np.linalg.norm(a - a.mean(0), axis=1).mean())
