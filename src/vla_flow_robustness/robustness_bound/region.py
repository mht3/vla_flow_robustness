"""Probability mass of the clean action region A = {a : ||a - a_bar|| <= R} under the perturbed distribution Q.

Lower bounds on Q(A) from the paper: the Wasserstein-Markov bound (eq. 44) from W2(P, Q) <= B, and the residual
envelope (eq. 47) from first-order predictions a_hat' = Pi(z_N + delta_hat_N) of the perturbed actions. Both are
certified only with the full B (first order + residual) and a calibrated envelope b_N; fed the first-order term alone
(B-hat, b_N = 0) they are first-order predictions of those bounds.
"""

import numpy as np
from scipy.stats import beta as beta_dist


def clean_region(calib, coverage, alpha):
    """a_bar = mean of the first half of the clean calibration draws; R = the order statistic of the second half's
    distances to a_bar that bounds P(A) >= coverage with confidence 1 - alpha (tolerance_rank)."""
    calib = np.asarray(calib, dtype=np.float64)
    half = len(calib) // 2
    k = tolerance_rank(half, 1 - coverage, alpha)
    if k is None:
        raise ValueError(f"no order statistic of {half} draws covers {coverage} with confidence {1 - alpha}")
    a_bar = calib[:half].mean(0)
    R = float(np.sort(np.linalg.norm(calib[half:] - a_bar, axis=1))[k - 1])
    return dict(a_bar=a_bar, R=R, k=k, n=half)


def cp_lower(x, n, alpha):
    """One-sided (1 - alpha) Clopper-Pearson lower bound on a proportion from x successes in n trials."""
    return 0.0 if x == 0 else float(beta_dist.ppf(alpha, x, n - x + 1))


def tolerance_rank(n, miss, alpha):
    """Smallest order-statistic rank that exceeds the (1 - miss) quantile with probability >= 1 - alpha (None if no
    rank of n draws does)."""
    k = np.arange(1, n + 1)
    ok = np.flatnonzero(beta_dist.cdf(1 - miss, k, n - k + 1) <= alpha)
    return int(k[ok[0]]) if len(ok) else None


def wasserstein_mass_bound(r_clean, R, B):
    """max_eps [P(A_-eps) - B^2 / eps^2]_+ with P(A_-eps) counted on clean distances r = ||a - a_bar||.

    The count drops only at eps = R - r_(i), where it is still i / n, so the maximum is attained at one of them."""
    r = np.sort(np.asarray(r_clean, dtype=np.float64))
    i = np.arange(1, len(r) + 1)[r < R]
    if B == 0:
        return len(i) / len(r)
    return max(0.0, float((i / len(r) - B**2 / (R - r[: len(i)]) ** 2).max(initial=0.0)))


def residual_envelope_bound(a_hat_prime, a_bar, R, b_N=0.0, beta=0.0):
    """[Pr{||a_hat' - a_bar|| + b_N <= R} - beta]_+ (eq. 47), the probability counted on the predictions a_hat'."""
    inside = np.linalg.norm(np.asarray(a_hat_prime, dtype=np.float64) - a_bar, axis=1) + b_N <= R
    return max(0.0, float(inside.mean()) - beta)
