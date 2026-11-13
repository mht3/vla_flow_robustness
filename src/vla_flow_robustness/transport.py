"""Distances between the clean and perturbed action distributions P and Q, from samples a ~ P, a' ~ Q.

Rows of `a` and `a_prime` are shared-noise pairs: row i of both came from the same initial flow noise z_0.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

N_EXEC, ACTION_DIM = 10, 7


def executed(z, steps=N_EXEC, action_dim=ACTION_DIM):
    """S: the executed chunk, the first `steps` actions of the real `action_dim` coordinates, flattened.

    Coordinates are selected before flattening; padded action dimensions never enter a distance.
    """
    z = np.asarray(z, dtype=np.float64)
    return z[..., :steps, :action_dim].reshape(*z.shape[:-2], steps * action_dim)


def _cloud_pair(a, a_prime):
    x, y = np.asarray(a, dtype=np.float64), np.asarray(a_prime, dtype=np.float64)
    if x.ndim != 2 or x.shape != y.shape or 0 in x.shape:
        raise ValueError("expected two nonempty clouds with matching sample counts and feature dimensions")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("action clouds must contain only finite values")
    return x, y


def paired_rms(a, a_prime):
    """(E ||a' - a||^2)^(1/2) over shared-noise pairs: the cost of one coupling, so an upper bound on W2."""
    x, y = _cloud_pair(a, a_prime)
    d = y - x
    return float(np.sqrt(np.mean(np.sum(d**2, axis=1))))


def w2(a, a_prime, return_assignment=False):
    """Exact empirical W2 between two equal-size clouds by optimal assignment on squared distances."""
    x, y = _cloud_pair(a, a_prime)
    cost = cdist(x, y, "sqeuclidean")
    i, j = linear_sum_assignment(cost)
    value = float(np.sqrt(cost[i, j].mean()))
    return (value, j) if return_assignment else value


def transport(a, a_prime):
    """The shared-noise cost C and its split C^2 = W2^2 + E^2, with W2^2 = |mean shift|^2 + D^2.

    D is the W2 distance after centering both clouds (the change of shape); E is the excess of the shared-noise
    pairing over the optimal assignment; `repaired` is the share of draws the optimal assignment re-pairs.
    """
    x, y = _cloud_pair(a, a_prime)
    if len(x) < 2:
        raise ValueError("expected two matching clouds with at least two draws")
    b = (y - x).mean(0)
    c2 = paired_rms(x, y) ** 2
    w, j = w2(x, y, return_assignment=True)
    shape = w2(x - x.mean(0), y - y.mean(0))
    return dict(
        C=np.sqrt(c2),
        W2=w,
        mean=float(np.linalg.norm(b)),
        D=shape,
        E=float(np.sqrt(max(0.0, c2 - w**2))),
        repaired=float(np.mean(j != np.arange(len(x)))),
    )
