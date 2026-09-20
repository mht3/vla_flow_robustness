import numpy as np
import pytest

from vla_flow_robustness.robustness_bound.flow_deviation import (
    first_order_trajectory,
    jacobian_products,
    one_step_residual,
    rms,
)

N, n, d, m = 10, 32, 6, 4
h = 1.0 / N


def test_rms_is_root_mean_squared_norm():
    x = np.zeros((4, 2, 3))
    x[:, 0, 0] = 1
    x[0, 1, 2] = 2
    assert rms(x) == pytest.approx(np.sqrt((4 + 4) / 4))


def flows(psi, c, c_prime, z0):
    z, z_prime = [z0], [z0]
    for k in range(N):
        z.append(psi(k, z[-1], c))
        z_prime.append(psi(k, z_prime[-1], c_prime))
    return np.stack(z), np.stack(z_prime)


def test_first_order_term_is_exact_for_a_flow_affine_in_state_and_context():
    """psi_k(z | c) = A_k z + h G_k c: J^z_k = A_k, J^c_k = h G_k, and every residual e_k vanishes."""
    rng = np.random.default_rng(0)
    A, G = np.eye(d) + 0.1 * rng.normal(size=(N, d, d)), rng.normal(size=(N, d, m))
    c, dc = rng.normal(size=m), rng.normal(size=m)
    psi = lambda k, z, c: z @ A[k].T + h * G[k] @ c                    # noqa: E731
    z, z_prime = flows(psi, c, c + dc, rng.normal(size=(n, d)))
    delta = z_prime - z
    drive = np.stack([np.broadcast_to(h * G[k] @ dc, (n, d)) for k in range(N)])
    assert np.allclose(first_order_trajectory(lambda k, x: x @ A[k].T, drive), delta)
    J_delta = np.stack([delta[k] @ A[k].T for k in range(N)])
    assert np.allclose(one_step_residual(delta, J_delta, drive), 0)


def test_only_the_perturbed_state_jacobian_is_exact_when_the_context_scales_the_state():
    """psi_k(z | c) = (I + h diag(c)) z: the exact forcing is exact with J^z'_k, not with the clean J^z_k."""
    rng = np.random.default_rng(1)
    c, c_prime = rng.normal(size=d), rng.normal(size=d)
    psi = lambda k, z, c: z + h * z * c                                # noqa: E731
    z, z_prime = flows(psi, c, c_prime, rng.normal(size=(n, d)))
    phi = np.stack([psi(k, z[k], c_prime) - psi(k, z[k], c) for k in range(N)])
    assert np.allclose(first_order_trajectory(lambda k, x: x * (1 + h * c_prime), phi), z_prime - z)
    assert not np.allclose(first_order_trajectory(lambda k, x: x * (1 + h * c), phi), z_prime - z)


def test_residuals_transport_to_the_endpoint_error():
    """delta_N - delta_hat_N = sum_l T_{N,l+1} e_l."""
    rng = np.random.default_rng(4)
    J = np.eye(d) + 0.2 * rng.normal(size=(N, d, d))
    drive, e = rng.normal(size=(N, d)), rng.normal(size=(N, d))
    delta = [np.zeros(d)]
    for k in range(N):
        delta.append(J[k] @ delta[-1] + drive[k] + e[k])
    delta_hat = first_order_trajectory(lambda k, x: J[k] @ x, drive)
    T = jacobian_products(J)
    assert np.allclose(T[3][0], J[2] @ J[1] @ J[0])
    assert np.allclose(delta[N] - delta_hat[N], sum(T[N][l + 1] @ e[l] for l in range(N)))
