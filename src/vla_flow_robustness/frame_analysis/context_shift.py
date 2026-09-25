"""Matched context-change sizes across perturbation families: which ||Delta o|| along each ray gives the same ||Delta c||_F.

The study behind the context-magnitude figure asks whether the size of the context change alone predicts the shift
of the executed-action distribution. Comparing families at equal ||Delta o|| does not answer that, because the
backbone amplifies each image direction differently. So every family is sampled at the SAME list of ||Delta c||_F
values. A calibration ladder measures ||Delta c||_F(||Delta o||) along each ray, and `invert` reads off the
||Delta o|| that reaches each target.

Pure numpy; the GPU side is scripts/run_context_shift.
"""

import numpy as np


def invert(du, dc, target):
    """The smallest ||Delta o|| on the ladder (du ascending, dc = ||Delta c||_F measured there) whose ||Delta c||_F
    reaches `target`, by log-log interpolation between the two ladder points around the first crossing.

    The first crossing, not a fit: along a ray the context change can stall or turn back once the clip to [-1, 1]
    bites, and only the rising part before that point is a well-defined size. None if the ladder never reaches
    `target` or starts above it.
    """
    du, dc = np.asarray(du, dtype=np.float64), np.asarray(dc, dtype=np.float64)
    if not dc[0] <= target:               # also refuses a NaN ladder start
        return None
    above = np.nonzero(dc >= target)[0]
    if not len(above):
        return None
    i = int(above[0])
    if i == 0 or dc[i] == target:
        return float(du[i])
    t = (np.log(target) - np.log(dc[i - 1])) / (np.log(dc[i]) - np.log(dc[i - 1]))
    return float(np.exp(np.log(du[i - 1]) + t * (np.log(du[i]) - np.log(du[i - 1]))))


def common_targets(ladders, n, dc_min):
    """`n` log-spaced ||Delta c||_F values from `dc_min` to the largest value EVERY family's ladder reaches, so each
    target is matched in all families. `ladders` is {family: (du, dc)}."""
    top = min(float(np.max(dc)) for _, dc in ladders.values())
    if top <= dc_min:
        raise ValueError(f"the families only share ||Delta c||_F up to {top:.3g}, below dc_min {dc_min:.3g}")
    return np.geomspace(dc_min, top, n)
