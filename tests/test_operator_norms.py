"""Power-iteration norms of the clean flow against dense singular values on a small linear policy."""

from dataclasses import dataclass

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vla_flow_robustness.frame_analysis.operator_norms import (  # noqa: E402
    clean_norms,
    exact_norms,
    power,
    step_norms,
)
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


@pytest.mark.parametrize("batch", [70, 35, 14, 10, 7, 5, 2, 1])
def test_exact_norms_do_not_depend_on_how_many_unit_rows_are_swept_at_once(batch):
    """All 70 rows at once needs ~28 GB on pi0.5 and OOMs on a 32 GB card, so `exact_norms` sweeps them in chunks
    of the context's batch. The Gram matrix needs every row, so the chunks are concatenated before the eigenvalue;
    the answer must not move."""
    policy = LinearPolicy()
    rows = N_EXEC * ACTION_DIM
    z = torch.zeros(N + 1, 1, CHUNK, DIM, dtype=torch.float64)
    full = exact_norms(policy, Ctx((torch.zeros(rows, M, dtype=torch.float64),)), z)
    got = exact_norms(policy, Ctx((torch.zeros(batch, M, dtype=torch.float64),)), z)
    for key in ("tau", "sigma", "tau_steps", "sigma_steps"):
        assert np.allclose(got[key], full[key], rtol=1e-6, atol=1e-9), key


def test_exact_norms_reject_a_context_batch_that_does_not_divide_the_executed_coordinates():
    policy = LinearPolicy()
    z = torch.zeros(N + 1, 1, CHUNK, DIM, dtype=torch.float64)
    with pytest.raises(ValueError, match="divide"):
        exact_norms(policy, Ctx((torch.zeros(9, M, dtype=torch.float64),)), z)


def test_step_norms_match_dense_singular_values_at_every_step():
    """`step_norms` is the power-iteration function that writes the shipped step_norms.npz, and
    flow_deviation.step_operators slices its rows as tau[k - 1, :k]. Only `exact_norms` was checked against dense
    singular values before, so a transposed or shifted row here would have gone unnoticed."""
    policy = LinearPolicy()
    d = CHUNK * DIM
    z = torch.zeros(N + 1, 2, CHUNK, DIM, dtype=torch.float64)
    got = step_norms(policy, Ctx((torch.zeros(2, M, dtype=torch.float64),)), z, iters=400)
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

    assert got["tau"].shape == (N, N, 2) and got["sigma"].shape == (N, 2)
    for k in range(1, N + 1):
        for l in range(k):
            assert got["tau"][k - 1, l, 0] == pytest.approx(top(S @ T(k, l)), rel=1e-5)
        assert np.all(got["tau"][k - 1, k:] == 0)                       # l >= k is not part of the sum
        assert got["sigma"][k - 1, 0] == pytest.approx(
            top(S @ sum(T(k, l) @ Jc[l] for l in range(k))), rel=1e-5)
    # the last row IS clean_norms' endpoint: the same seeded start vectors, so the same numbers
    end = clean_norms(policy, Ctx((torch.zeros(2, M, dtype=torch.float64),)), z, iters=400)
    assert np.allclose(got["tau"][-1], end["tau"], rtol=1e-5) and np.allclose(got["sigma"][-1], end["sigma"], rtol=1e-5)


def test_power_iteration_is_a_lower_bound_and_stalls_on_a_near_identity_operator():
    """`power` returns ||A x|| for a unit x, so it never exceeds ||A||_2 -- every norm in this module is an estimate
    FROM BELOW, and an under-estimate makes the bound invalid rather than merely loose.

    The shipped run uses iters=10 on J^z_k = I + h du/dz, which is NEAR-IDENTITY: its singular values are clustered,
    the method's error decays like (s2/s1)^(2 iters), and ten iterations leave a multi-percent deficit. On the
    spatial_t0_step20 run the deficit is at least 3.7% (measured against the gain row 0 actually realises; see
    overnight/findings/agent1_theorem1_audit.md), which is why this stall is pinned here rather than assumed away."""
    torch.manual_seed(0)
    d = 400
    A = torch.randn(d, d, dtype=torch.float64) / d**0.5
    op = torch.eye(d, dtype=torch.float64) + 0.1 * A                  # the shape of J^z_k = I + h du/dz
    exact = float(torch.linalg.svdvals(op)[0])
    x = (torch.randn(1, d, dtype=torch.float64),)

    def run(iters):
        return float(power(lambda v: (v[0] @ op.T,), lambda y: (y[0] @ op,), x, iters)[0])

    ten, many = run(10), run(2000)
    assert ten <= exact and many <= exact * (1 + 1e-6)                # always from below (row_norm is float32)
    assert many == pytest.approx(exact, rel=1e-3)                     # it does converge, eventually
    assert exact - ten > 0.02 * exact                                 # but ten iterations are far short
    assert run(10) <= run(30) <= run(100) <= run(300)                 # and it climbs monotonically toward it
