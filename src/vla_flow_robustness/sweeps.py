"""Match perturbation strength to a measured context displacement."""

import numpy as np
from scipy.optimize import brentq

MAX_STRENGTH = dict(brightness=10., contrast=100., noise=300., blur=30., saturation=100., warp=12.)


def match_strength(measure, target, maximum, rtol=0.002):
    """Find the first sampled crossing, then refine it; never assume global monotonicity.

    ``measure(strength)`` returns ||Delta c||. Cache its scalar values when matching
    several targets. Unreachable targets and discontinuous crossings raise errors.
    """
    if not np.isfinite([target, maximum, rtol]).all() or target < 0 or min(maximum, rtol) <= 0:
        raise ValueError("target must be nonnegative; maximum and rtol must be positive and finite")
    tolerance = max(1e-6, rtol * target)

    def residual(strength):
        value = float(measure(strength))
        if not np.isfinite(value) or value < 0:
            raise ValueError("Measured context displacement must be finite and nonnegative")
        return value - target

    lo, flo = 0., residual(0.)
    if abs(flo) <= tolerance:
        return lo
    peak = flo + target
    for hi in np.geomspace(maximum * 1e-8, maximum, 48):
        fhi = residual(hi)
        peak = max(peak, fhi + target)
        if abs(fhi) <= tolerance:
            return float(hi)
        if flo * fhi < 0:
            strength = brentq(residual, lo, hi, xtol=1e-10, rtol=1e-6, maxiter=64)
            if abs(residual(strength)) > tolerance:
                raise ValueError(f"Cannot match delta c={target:g} within {rtol:.1%}; the response may be discontinuous")
            return float(strength)
        lo, flo = hi, fhi
    raise ValueError(f"delta c={target:g} is unreachable on the sampled strength range [0, {maximum:g}] "
                     f"(largest measured displacement {peak:g}); change the target, patch, or --max-strength")
