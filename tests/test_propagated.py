"""The direction-keeping backbone term on small stand-ins whose Hessians are known in closed form.

Eq. 41 charges the backbone remainder e_c = Delta c - J_VLM Delta o the operator norm sigma of the context-to-action
chain L. The replacement carries the remainder through L as a vector (curvature.propagated_vlm_curvature):

    ||L e_c|| <= (1/2) ||Delta o||^2 sup_s ||L grad^2 VLM(o + s Delta o)[v_o, v_o]|| <= sigma (1/2) M^VLM ||Delta o||^2,

by eq. 42's integral remainder with L taken inside the integral.
"""

from dataclasses import dataclass

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vla_flow_robustness.frame_analysis import curvature  # noqa: E402
from vla_flow_robustness.robustness_bound.transport import ACTION_DIM, N_EXEC  # noqa: E402


def test_segment_T2_bounds_the_propagated_remainder_and_the_operator_form_overcharges_a_wide_chain():
    """The inequality itself, in numpy (no repo code): c = tanh(W o) through a random 3 x 400 chain L. The vector
    form holds on every draw, never exceeds the operator form, and is far below it, because a generic direction
    sees ~ ||L||_F / sqrt(400) of the gain sigma."""
    g = np.random.default_rng(0)
    W, L = g.normal(size=(400, 6)), g.normal(size=(3, 400))
    sigma = np.linalg.svd(L, compute_uv=False)[0]
    grid = np.linspace(0.0, 1.0, 201)

    def hess(x, v):                                            # grad^2 tanh(W x)[v, v], per coordinate
        t = np.tanh(W @ x)
        return -2 * t * (1 - t**2) * (W @ v) ** 2

    ratios = []
    for _ in range(25):
        o, u = g.normal(size=6), g.normal(size=6)
        d_o = g.uniform(0.05, 1.5) * u / np.linalg.norm(u)
        theta, v = np.linalg.norm(d_o), d_o / np.linalg.norm(d_o)
        e_c = np.tanh(W @ (o + d_o)) - np.tanh(W @ o) - (1 - np.tanh(W @ o) ** 2) * (W @ d_o)
        segment = 0.5 * theta**2 * max(np.linalg.norm(L @ hess(o + s * d_o, v)) for s in grid)
        operator = 0.5 * theta**2 * max(np.linalg.norm(hess(o + s * d_o, v)) for s in grid) * sigma
        assert np.linalg.norm(L @ e_c) <= segment * (1 + 1e-9)
        assert segment <= operator * (1 + 1e-12)
        ratios.append(operator / segment)
    assert np.median(ratios) > 5


@dataclass(frozen=True)
class Obs:
    images: tuple

    @property
    def cameras(self):
        return [0, 1]


@dataclass(frozen=True)
class Ctx:
    tensors: tuple

    @property
    def batch(self):
        return self.tensors[0].shape[0]


class Stub:
    """Backbone c = (tanh(x_0 W_0^T), tanh(x_1 W_1^T)), one tensor per camera; sampler v(z | c) = a_k tanh(z) A^T +
    c_0 C_0^T + c_1 C_1^T. Both second derivatives and the chain are closed form."""

    N, dt = 4, -0.25

    def __init__(self, d, m, pixels):
        g = torch.Generator().manual_seed(0)
        self.W = [0.3 * torch.randn(m, pixels, generator=g, dtype=torch.float64) for _ in range(2)]
        self.A = 0.3 * torch.randn(d, d, generator=g, dtype=torch.float64)
        self.C = [torch.randn(d, m, generator=g, dtype=torch.float64) for _ in range(2)]

    def context(self, obs):
        return Ctx(tuple(torch.tanh(x.flatten(1) @ W.T) for x, W in zip(obs.images, self.W, strict=True)))

    def jacobian(self, z, k):
        return (1 + k) * self.A * (1 - torch.tanh(z) ** 2)[None, :]

    def velocity_jvp(self, c, z, dz, k, dc):
        flat = torch.stack([self.jacobian(zi, k) @ di for zi, di in zip(z.flatten(1), dz.flatten(1), strict=True)])
        return None, (flat + dc[0] @ self.C[0].T + dc[1] @ self.C[1].T).reshape(z.shape)


def test_propagated_vlm_curvature_is_the_clean_chain_applied_to_the_hessian_at_each_point_of_the_segment(monkeypatch):
    monkeypatch.setattr(curvature, "valid_norm", lambda c1, t: float(sum((x**2).sum() for x in t) ** 0.5))
    chunk, dim, m, draws, batch = 11, ACTION_DIM + 2, 5, 4, 2             # chunk > N_EXEC, dim > ACTION_DIM: the
    policy = Stub(chunk * dim, m, 12)                                     # executed norm is a genuine subset
    g = torch.Generator().manual_seed(1)
    o = Obs(tuple(0.5 * torch.randn(1, 3, 2, 2, generator=g, dtype=torch.float64) for _ in range(2)))
    tangent = tuple(0.7 * torch.randn(1, 3, 2, 2, generator=g, dtype=torch.float64) for _ in range(2))
    z = torch.randn(policy.N + 1, draws, chunk, dim, generator=g, dtype=torch.float64)
    c = Ctx(tuple(torch.zeros(batch, m, dtype=torch.float64) for _ in range(2)))
    grid = (0.0, 0.5, 1.0)
    got = curvature.propagated_vlm_curvature(policy, o, tangent, c, None, z, grid)

    theta = float(torch.sqrt(sum((t**2).sum() for t in tangent)))
    for i, s in enumerate(grid):
        H = []
        for x, dx, W in zip(o.images, tangent, policy.W, strict=True):   # grad^2 tanh(W x)[v, v] at o + s Delta o
            t = torch.tanh((x + s * dx).flatten(1) @ W.T)
            H.append(-2 * t * (1 - t**2) * ((dx / theta).flatten(1) @ W.T) ** 2)
        assert got["M_VLM"][i] == pytest.approx(float(sum((h**2).sum() for h in H) ** 0.5), rel=1e-6)
        drive = (policy.dt * (H[0] @ policy.C[0].T + H[1] @ policy.C[1].T))[0].numpy()
        for j in range(draws):                 # d_{k+1} = (I + dt J(z_k)) d_k + dt J^c H(s), d_0 = 0
            d = np.zeros(chunk * dim)
            for k in range(policy.N + 1):
                assert got["full"][i, k, j] == pytest.approx(np.linalg.norm(d), rel=1e-6, abs=1e-14)
                ex = np.linalg.norm(d.reshape(chunk, dim)[:N_EXEC, :ACTION_DIM])
                assert got["executed"][i, k, j] == pytest.approx(ex, rel=1e-6, abs=1e-14)
                if k < policy.N:
                    d = d + policy.dt * policy.jacobian(z[k, j].flatten(), k).numpy() @ d + drive
    assert got["full"].shape == (len(grid), policy.N + 1, draws)
    assert got["eps"].shape == (len(grid), 2) and got["gap"].shape == got["M_VLM_max"].shape == (len(grid),)
    with pytest.raises(ValueError, match="direction"):
        curvature.propagated_vlm_curvature(policy, o, tuple(0 * t for t in tangent), c, None, z, grid)
