"""Theorem 2 and Corollary 1, with the five-PC KDE region from Appendix A.4."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax
from scipy.stats import gaussian_kde


def mass_bound(margins, budget):
    """Exact finite-sample optimum over lambda >= 0 in Eq. 40.

    The concave piecewise-linear objective is maximized at zero or 1/d_i².
    This is a plug-in probability estimate, without a population confidence bound.
    """
    d = np.asarray(margins, dtype=np.float64)
    if d.ndim != 1 or not len(d) or not np.isfinite(d).all() or np.any(d < 0):
        raise ValueError("margins must be a nonempty, finite, nonnegative vector")
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("budget must be finite and nonnegative")
    squared = np.sort(d**2)
    kinks = np.unique(squared[squared > 0])
    if not len(kinks):
        return 0.0
    below = np.searchsorted(squared, kinks, side="left")
    partial = np.r_[0, np.cumsum(squared)][below]
    values = (len(d) - below + partial / kinks) / len(d) - budget**2 / kinks
    return float(np.clip(values.max(initial=0), 0, 1))


@dataclass
class ActionRegion:
    mean: np.ndarray
    axes: np.ndarray
    density: gaussian_kde
    threshold: float
    explained_variance: float

    @classmethod
    def fit(cls, fitting, calibration, components=5, coverage=0.95):
        """PCA/KDE on one clean set; density threshold on a separate clean set."""
        x, cal = np.asarray(fitting, dtype=float), np.asarray(calibration, dtype=float)
        if x.ndim != 2 or cal.ndim != 2 or x.shape[1] != cal.shape[1] or not len(cal):
            raise ValueError("fitting and calibration must be nonempty clouds with matching dimensions")
        if not np.isfinite(x).all() or not np.isfinite(cal).all():
            raise ValueError("Action clouds must be finite")
        if not 0 < coverage < 1 or not 1 <= components < min(x.shape):
            raise ValueError("Invalid coverage or PCA dimension")
        mean = x.mean(0)
        _, s, vt = np.linalg.svd(x - mean, full_matrices=False)
        if s[components - 1] <= np.finfo(float).eps * max(x.shape) * s[0]:
            raise ValueError("Clean action cloud is rank deficient; reduce components")
        axes = vt[:components]
        kde = gaussian_kde(((x - mean) @ axes.T).T)  # SciPy's default Scott bandwidth
        threshold = float(np.quantile(-kde.logpdf(((cal - mean) @ axes.T).T), coverage))
        return cls(mean, axes, kde, threshold, float(np.sum(s[:components]**2) / np.sum(s**2)))

    def project(self, samples):
        return (np.asarray(samples, dtype=float) - self.mean) @ self.axes.T

    def contains(self, samples):
        return -self.density.logpdf(self.project(samples).T) <= self.threshold

    def margins(self, samples, batch_size=256):
        """Analytic margin lower bounds from grad f and Hessian f <= H^-1.

        The PCA projection is orthonormal, so projected margins also lower-bound
        distances to the complement of this cylindrical region in action space.
        """
        points = self.project(samples)
        centers, precision = self.density.dataset.T, self.density.inv_cov
        curvature = 1.0 / np.linalg.eigvalsh(self.density.covariance)[0]
        result = []
        for start in range(0, len(points), batch_size):
            x = points[start:start + batch_size]
            f = -self.density.logpdf(x.T)
            distances = cdist(x, centers, "mahalanobis", VI=precision)**2
            weights = softmax(-0.5 * distances, axis=1)
            gradient = (x - weights @ centers) @ precision
            g = np.linalg.norm(gradient, axis=1)
            slack = np.maximum(self.threshold - f, 0)
            # Rationalized quadratic root avoids cancellation near the boundary.
            denom = np.sqrt(g**2 + 2 * curvature * slack) + g
            result.append(np.divide(2 * slack, denom, out=np.zeros_like(slack), where=denom > 0))
        return np.concatenate(result)


def retention(region, evaluation, bound, translation=None, residual_bound=None, perturbed=None):
    """Evaluate unshifted and optionally translation-adjusted retention estimates."""
    result = {"clean_coverage": float(region.contains(evaluation).mean()),
              "retention_estimate": mass_bound(region.margins(evaluation), bound),
              "explained_variance": region.explained_variance,
              "density_threshold": region.threshold}
    if translation is not None:
        if residual_bound is None:
            raise ValueError("Translation adjustment requires a residual budget")
        result["translated_retention_estimate"] = mass_bound(region.margins(evaluation + translation), residual_bound)
    if perturbed is not None:
        result["perturbed_coverage"] = float(region.contains(perturbed).mean())
    return result
