"""The composite-map bound of frame_analysis/composite on a ray whose curvature is known exactly (CPU).

G is probed only through F(r) = J_G(o + r u) u, so a synthetic F pins every quantity down: with
F(r) = a + b r + c r^2 the composite has grad^2 G(o + r u)[u, u] = b + 2 c r and the exact Taylor remainder at
size theta is theta^2 / 2 b + theta^3 / 3 c. The tests check that

* the central difference at r = 0 returns ||b|| exactly (a one-sided difference would not),
* the segment max only sees the grid inside [0, theta] and grows with theta,
* the integral form DOMINATES the exact remainder, which is the property that makes it a bound,
* the three slacks order as integral <= segment when the curvature grows along the segment, and every B is the
  first-order term plus its own slack.
"""

import numpy as np
import pytest

from vla_flow_robustness.frame_analysis.composite import (
    composite_terms,
    curvature_at_zero,
    curvature_ladder,
    remainder_integral,
    rms,
    segment_curvature,
    segment_max,
)

DRAWS, DIM = 4, 3
RADII = np.array([-0.1, -0.05, -0.02, -0.01, 0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0])


def probes(a, b, c):
    """F(r) = a + b r + c r^2 and its integral G(o + r u) - G(o) = a r + b r^2 / 2 + c r^3 / 3."""
    r = RADII[:, None, None]
    return {"radii": RADII, "du_norm": np.abs(RADII),
            "F": a[None] + r * b[None] + r**2 * c[None],
            "G": r * a[None] + r**2 / 2 * b[None] + r**3 / 3 * c[None]}


@pytest.fixture
def quadratic():
    gen = np.random.default_rng(0)
    a = gen.normal(size=(DRAWS, DIM))
    b = gen.normal(size=(DRAWS, DIM)) * 0.1
    c = gen.normal(size=(DRAWS, DIM)) * 0.01
    return a, b, c, probes(a, b, c)


def test_curvature_at_zero_is_the_second_derivative_and_needs_a_symmetric_pair(quadratic):
    _, b, _, p = quadratic
    value, eps = curvature_at_zero(p)
    assert eps == 0.01                                          # the finest radius that has a negative twin
    assert np.allclose(value, np.linalg.norm(b, axis=1))        # the odd c r^2 term cancels exactly
    ladder = curvature_ladder(p)
    assert set(ladder) == {0.01, 0.02, 0.05, 0.1}
    assert all(v == pytest.approx(rms(np.linalg.norm(b, axis=1))) for v in ladder.values())
    one_sided = {**p, "radii": np.where(p["radii"] < 0, np.abs(p["radii"]) + 100, p["radii"])}
    with pytest.raises(ValueError, match="symmetric"):
        curvature_at_zero(one_sided)


def test_segment_curvature_tracks_b_plus_two_c_r(quadratic):
    _, b, c, p = quadratic
    mid, slope = segment_curvature(p)
    assert np.allclose(mid, (RADII[:-1] + RADII[1:]) / 2)
    assert np.allclose(slope, np.linalg.norm(b[None] + 2 * mid[:, None, None] * c[None], axis=2))


def test_segment_max_is_confined_to_the_segment_and_is_monotone(quadratic):
    _, _, _, p = quadratic
    values = [rms(segment_max(p, theta)) for theta in (0.01, 0.1, 1.0, 10.0)]
    assert values == sorted(values)                    # |b + 2 c r| grows here, so a longer segment cannot shrink
    mid = segment_curvature(p)[0]
    inside = rms(segment_curvature(p)[1][(mid > 0) & (mid <= 1.0)].max(axis=0))
    assert rms(segment_max(p, 1.0)) == pytest.approx(inside)
    assert rms(segment_max(p, 1e-6)) > 0               # a theta under the grid still reports the finest midpoint


def test_the_integral_form_dominates_the_exact_remainder(quadratic):
    _, b, c, p = quadratic
    for theta in (0.05, 0.2, 1.0, 5.0, 10.0):
        exact = np.linalg.norm(theta**2 / 2 * b + theta**3 / 3 * c, axis=1)
        # the trapezoid is the accurate value (a few % on a 1-2-5 grid) but may sit slightly UNDER the integral
        assert np.allclose(remainder_integral(p, theta), exact, rtol=6e-2), theta
        upper = remainder_integral(p, theta, conservative=True)     # the conservative rule always dominates
        assert np.all(upper >= exact), theta
        assert np.all(upper <= 1.6 * exact), theta                  # and costs under 60% on a 1-2-5 grid, not a factor


def test_remainder_integral_interpolates_a_theta_between_grid_points(quadratic):
    _, _, _, p = quadratic
    assert np.all(remainder_integral(p, 0.7) > remainder_integral(p, 0.5))
    assert np.all(remainder_integral(p, 0.7) < remainder_integral(p, 1.0))
    with pytest.raises(ValueError, match="r = 0"):
        remainder_integral({**p, "radii": p["radii"] + 1.0}, 1.0)


def test_composite_terms_are_first_order_plus_their_own_slack(quadratic):
    a, _, _, p = quadratic
    theta = 5.0
    got = composite_terms(p, theta)
    assert got["first_order"] == pytest.approx(theta * rms(np.linalg.norm(a, axis=1)))
    for name in ("local", "segment", "integral"):
        assert got[f"B_{name}"] == pytest.approx(got["first_order"] + got[f"slack_{name}"])
    assert got["slack_local"] == pytest.approx(0.5 * got["M_G_0"] * theta**2)
    assert got["slack_segment"] == pytest.approx(0.5 * got["M_G_seg"] * theta**2)
    # with a curvature that grows along the ray the segment max is above the value at the clean point, and the
    # integral sits between them: it is the only one of the three that is both a bound and not a worst case
    assert got["slack_local"] < got["slack_integral"] < got["slack_segment"]
    assert got["exact_shift"] == pytest.approx(rms(np.linalg.norm(p["G"][list(RADII).index(theta)], axis=1)))
