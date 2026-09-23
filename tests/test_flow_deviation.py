import numpy as np
import pytest

from vla_flow_robustness.robustness_bound.flow_deviation import (
    envelope,
    first_order_trajectory,
    flow_slack,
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


# ---------------------------------------------------------------------------------------------------------------
# Theorem 1 end to end on a flow whose nonlinearity is exactly quadratic, so every constant of eq. 39-41 is known
# in closed form and the bound can be checked against the deviation it claims to bound.
# ---------------------------------------------------------------------------------------------------------------


class QuadraticFlow:
    """u_k(z | c) = A_k z + C_k c + (1/2) (x^T S_k x) w_k on the joint x = [z; c], stepped by psi_k = z + h u_k.

    The Hessian is constant, so eq. 38's M_{k,v} = sup_{||v||=1} ||grad^2 u_k[v, v]|| = ||w_k|| max_i |lambda_i(S_k)|
    EXACTLY -- no power method, no estimate from below anywhere -- and eq. 46's remainder is
    e_k = (h/2) (Delta x_k^T S_k Delta x_k) w_k exactly. The Jacobians

        J^z_k = I + h (A_k + w_k (S_k x_k)_z^T),        J^c_k = h (C_k + w_k (S_k x_k)_c^T)

    depend on the clean state, so every operator norm below is per draw, as the shipped records are.
    """

    def __init__(self, d, m, N, seed=0):
        rng = np.random.default_rng(seed)
        self.d, self.m, self.N, self.h = d, m, N, 1.0 / N
        self.A = [rng.normal(size=(d, d)) * (0.4 + 0.1 * k) for k in range(N)]
        self.C = [rng.normal(size=(d, m)) * 0.3 for _ in range(N)]
        self.S = [(lambda s: (s + s.T) / 2)(rng.normal(size=(d + m, d + m)) * 0.2) for _ in range(N)]
        self.w = [rng.normal(size=d) * 0.5 for _ in range(N)]

    def psi(self, k, z, c):
        x = np.concatenate([z, np.broadcast_to(c, (len(z), self.m))], 1)
        quad = np.einsum("ni,ij,nj->n", x, self.S[k], x)
        return z + self.h * (z @ self.A[k].T + c @ self.C[k].T + 0.5 * quad[:, None] * self.w[k])

    def jacobians(self, k, z, c):
        """(J^z_k, J^c_k) at each row of the clean state z, [draws, d, d] and [draws, d, m]."""
        g = np.concatenate([z, np.broadcast_to(c, (len(z), self.m))], 1) @ self.S[k]       # (S_k x)^T per draw
        Jz = np.eye(self.d) + self.h * (self.A[k] + np.einsum("i,nj->nij", self.w[k], g[:, : self.d]))
        Jc = self.h * (self.C[k] + np.einsum("i,nj->nij", self.w[k], g[:, self.d :]))
        return Jz, Jc

    def M(self, k):
        return float(np.abs(np.linalg.eigvalsh(self.S[k])).max() * np.linalg.norm(self.w[k]))

    def run(self, z0, c):
        z = [z0]
        for k in range(self.N):
            z.append(self.psi(k, z[-1], c))
        return np.stack(z)


def top(X):
    """Largest singular value of each matrix of a stack."""
    return np.linalg.svd(X, compute_uv=False)[..., 0]


def quadratic_record(flow, z, c, dc, n_exec):
    """The record `envelope` / `flow_slack` read, with every operator norm taken EXACTLY, per draw."""
    draws = z.shape[1]
    Sm = np.zeros((flow.d, flow.d))
    Sm[np.arange(n_exec), np.arange(n_exec)] = 1.0
    Jz = [flow.jacobians(k, z[k], c)[0] for k in range(flow.N)]
    Jc = [flow.jacobians(k, z[k], c)[1] for k in range(flow.N)]

    T = [np.broadcast_to(np.eye(flow.d), (draws, flow.d, flow.d)).copy() for _ in range(flow.N + 1)]
    for l in range(flow.N - 1, -1, -1):                       # T[l] = T_{N,l+1} = J^z_{N-1} ... J^z_{l+1}
        T[l] = T[l + 1] @ Jz[l + 1] if l + 1 < flow.N else T[l]
    first = [np.zeros((draws, flow.d))]
    for k in range(flow.N):
        first.append(np.einsum("nij,nj->ni", Jz[k], first[-1]) + Jc[k] @ dc)
    first = np.stack(first)
    return {
        "du_norm": 0.0, "h": flow.h, "dc_hat_norm": float(np.linalg.norm(dc)),
        "constants": {"M_flow": np.repeat(np.array([flow.M(k) for k in range(flow.N)])[:, None], draws, 1),
                      "M_VLM": 0.0},
        "forcing_norm": np.stack([np.linalg.norm(Jc[k] @ dc, axis=1) for k in range(flow.N)]),
        "first_order_norm": np.linalg.norm(first, axis=2),
        "norms": {"a": np.stack([top(Jz[k]) for k in range(flow.N)]),
                  "b": np.stack([top(Jc[k]) for k in range(flow.N)]),
                  "tau": np.stack([top(Sm @ T[l]) for l in range(flow.N)]),
                  "sigma": top(Sm @ sum(T[l] @ Jc[l] for l in range(flow.N)))},
        "step_norms": None,
    }, first


def test_the_eq40_envelope_and_eq41_flow_slack_really_bound_a_quadratic_flow():
    """eq. 40's r_k dominates ||delta_k|| and eq. 41's third term dominates the residual it stands for, when the
    constants really are the suprema the theorem asks for. This is the claim the shipped numbers rest on, and
    nothing else in the suite ever compares the envelope to a deviation it is supposed to bound."""
    draws, n_exec = 12, 4
    flow = QuadraticFlow(d=8, m=5, N=6)
    rng = np.random.default_rng(7)
    c, dc = rng.normal(size=flow.m), rng.normal(size=flow.m) * 0.2
    z0 = rng.normal(size=(draws, flow.d))
    z = flow.run(z0, c)
    delta = flow.run(z0, c + dc) - z
    rec, first = quadratic_record(flow, z, c, dc, n_exec)

    r, rho = envelope(rec)
    assert rho == pytest.approx(np.linalg.norm(dc))                       # eq. 39 with M_VLM = 0
    realised = np.linalg.norm(delta, axis=2)                              # [N+1, draws]
    assert np.all(realised <= r + 1e-12), "eq. 40's envelope does not dominate ||delta_k||"
    assert np.max(realised / np.maximum(r, 1e-300)) > 0.05                # and is not vacuously loose

    r_ref, _ = envelope(rec, refined=True)                                # the refinement: valid AND tighter here
    assert np.all(realised <= r_ref + 1e-12)
    assert np.all(r_ref <= r + 1e-12) and np.any(r_ref < r - 1e-12)

    # eq. 41's third term stands for (E ||sum_l S T_{N,l+1} e_l||^2)^(1/2), which is exactly the executed part of
    # the gap between the measurement and the first-order trajectory
    residual = rms((delta[-1] - first[-1])[:, :n_exec])
    assert residual <= flow_slack(rec) + 1e-12
    assert flow_slack(rec, refined=True) <= flow_slack(rec)
    # and Theorem 1 at the endpoint, with Delta c exact so the second term is 0
    assert rms(delta[-1][:, :n_exec]) <= rms(first[-1][:, :n_exec]) + flow_slack(rec) + 1e-12
