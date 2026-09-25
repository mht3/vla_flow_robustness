"""make_context_bound.tube_slack, Theorem 1's recursion that every curvature estimate goes through, and block_slack,
the worst case over delta_k by blocks in it."""

import numpy as np

from vla_flow_robustness.scripts.make_context_bound import block_slack, tube_slack


def inputs(seed, N=10, draws=16):
    rng = np.random.default_rng(seed)
    a, tau = rng.uniform(0.8, 1.05, (N, draws)), rng.uniform(0.3, 1.0, (N, draws))
    first = np.vstack([np.zeros(draws), np.cumsum(rng.uniform(1e-3, 1e-2, (N, draws)), 0)])      # delta-hat_0 = 0
    return rng, a, tau, first


def test_tube_slack_is_eqs_40_and_41():
    """A constant M_k that does not depend on R_k: r_{k+1} = ||J^z_k|| r_k + (h/2) M_k and T3 by hand."""
    rng, a, tau, first = inputs(0)
    h, M = 0.1, rng.uniform(1e-4, 1e-2, a.shape)
    t3, r, m = tube_slack(a, tau, first, h, lambda k, R: M[k])
    by_hand = [np.zeros(a.shape[1])]
    for k in range(len(a)):
        by_hand.append(a[k] * by_hand[-1] + h / 2 * M[k])
    assert np.allclose(r, by_hand, rtol=1e-12) and np.array_equal(m, M)
    assert np.isclose(t3, h / 2 * np.sqrt(np.mean(np.sum(tau * M, 0) ** 2)), rtol=1e-12)


def test_no_curvature_no_error():
    """With zero curvature the linear part is exact: r_k = 0 and T3 = 0, whatever ||delta-hat_k|| is."""
    _, a, tau, first = inputs(1)
    t3, r, _ = tube_slack(a, tau, first, 0.1, lambda k, R: 0 * R)
    assert t3 == 0 and not np.any(r)


def test_block_form_with_the_ball_constant():
    """A = M rho^2, B = 0, C = M gives A + 2 B R + C R^2 = M (R^2 + rho^2), the worst-direction form."""
    rng, a, tau, first = inputs(2)
    h, rho, M = 0.1, 37.0, rng.uniform(1e-7, 1e-5, a.shape)
    t3, r, shares = block_slack(a, tau, first, M * rho**2, np.zeros((len(a), 1)), M, h)
    t3_ball, r_ball, _ = tube_slack(a, tau, first, h, lambda k, R: M[k] * (R**2 + rho**2))
    assert np.isclose(t3, t3_ball, rtol=1e-12) and np.allclose(r, r_ball, rtol=1e-12)
    assert shares[1] == 0 and np.isclose(shares.sum(), 1.0)


def test_worst_case_blocks_only_add():
    """A larger mixed or state block can only raise T3 (the recursion is monotone in R and in the constants)."""
    rng, a, tau, first = inputs(3, draws=8)
    A = rng.uniform(1e-3, 1e-2, a.shape)
    base = block_slack(a, tau, first, A, np.zeros((len(a), 1)), np.zeros(a.shape), 0.1)[0]
    more = block_slack(a, tau, first, A, np.full((len(a), 1), 0.05), np.full(a.shape, 2.0), 0.1)[0]
    assert more > base
