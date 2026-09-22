"""Power-iteration norms of the clean flow against dense singular values on a small linear policy."""

from dataclasses import dataclass

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vla_flow_robustness.frame_analysis.operator_norms import clean_norms, exact_norms  # noqa: E402
from vla_flow_robustness.robustness_bound.transport import ACTION_DIM, N_EXEC  # noqa: E402

CHUNK, DIM, M, N = N_EXEC + 2, ACTION_DIM + 1, 6, 3


@dataclass(frozen=True)
class Ctx:
    tensors: tuple

    def with_tensors(self, tensors):
        return Ctx(tuple(tensors))


class LinearPolicy:
    """v_k(z | c) = z A_k^T + c C_k^T on the flattened state, so J^z_k = I + dt A_k and J^c_k = dt C_k."""

    N, dt = N, -1.0 / N

    def __init__(self):
        g = torch.Generator().manual_seed(0)
        d = CHUNK * DIM
        self.A = [torch.randn(d, d, generator=g, dtype=torch.float64) for _ in range(N)]
        self.C = [torch.randn(d, M, generator=g, dtype=torch.float64) for _ in range(N)]

    def velocity(self, c, z, k):
        return (z.flatten(1) @ self.A[k].T + c.tensors[0] @ self.C[k].T).reshape(z.shape)

    def velocity_jvp(self, c, z, dz, k, dc=None):
        out = dz.flatten(1) @ self.A[k].T + (0 if dc is None else dc[0] @ self.C[k].T)
        return None, out.reshape(z.shape)


def test_power_iteration_matches_dense_singular_values():
    policy = LinearPolicy()
    d = CHUNK * DIM
    z = torch.zeros(N + 1, 2, CHUNK, DIM, dtype=torch.float64)
    got = clean_norms(policy, Ctx((torch.zeros(2, M, dtype=torch.float64),)), z, iters=400)
    Jz = [np.eye(d) + policy.dt * A.numpy() for A in policy.A]
    Jc = [policy.dt * C.numpy() for C in policy.C]
    S = np.zeros((d, d))
    idx = np.arange(d).reshape(CHUNK, DIM)[:N_EXEC, :ACTION_DIM].ravel()
    S[idx, idx] = 1

    def top(X):
        return np.linalg.svd(X, compute_uv=False)[0]

    def T(l):                                    # T_{N,l+1} = J_{N-1} ... J_{l+1}
        out = np.eye(d)
        for k in range(l + 1, N):
            out = Jz[k] @ out
        return out

    for k in range(N):
        assert got["a"][k] == pytest.approx(top(Jz[k]), rel=1e-6)
        assert got["b"][k] == pytest.approx(top(Jc[k]), rel=1e-6)
        assert got["tau"][k] == pytest.approx(top(S @ T(k)), rel=1e-5)
    assert got["sigma"] == pytest.approx(top(S @ sum(T(l) @ Jc[l] for l in range(N))), rel=1e-5)


def test_exact_norms_match_dense_singular_values_at_every_step():
    policy = LinearPolicy()
    d, rows = CHUNK * DIM, N_EXEC * ACTION_DIM
    z = torch.zeros(N + 1, 1, CHUNK, DIM, dtype=torch.float64)
    got = exact_norms(policy, Ctx((torch.zeros(rows, M, dtype=torch.float64),)), z)
    Jz = [np.eye(d) + policy.dt * A.numpy() for A in policy.A]
    Jc = [policy.dt * C.numpy() for C in policy.C]
    S = np.zeros((d, d))
    idx = np.arange(d).reshape(CHUNK, DIM)[:N_EXEC, :ACTION_DIM].ravel()
    S[idx, idx] = 1

    def top(X):
        return np.linalg.svd(X, compute_uv=False)[0]

    def T(k, l):                                 # T_{k,l+1} = J_{k-1} ... J_{l+1}
        out = np.eye(d)
        for j in range(l + 1, k):
            out = Jz[j] @ out
        return out

    for k in range(1, N + 1):
        for l in range(k):
            assert got["tau_steps"][k - 1, l, 0] == pytest.approx(top(S @ T(k, l)), rel=1e-6)
        assert got["sigma_steps"][k - 1, 0] == pytest.approx(top(S @ sum(T(k, l) @ Jc[l] for l in range(k))), rel=1e-6)
    assert np.allclose(got["tau"][:, 0], got["tau_steps"][-1, :, 0]) and got["sigma"][0] == got["sigma_steps"][-1, 0]
