"""The a-priori row on a small stand-in policy whose Jacobians are known in closed form."""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vla_flow_robustness.frame_analysis.apriori import (  # noqa: E402
    apriori_run,
    apriori_states,
    context_tangent,
    forcing_norms,
    image_tangent,
)
from vla_flow_robustness.robustness_bound.flow_deviation import first_order_trajectory  # noqa: E402
from vla_flow_robustness.robustness_bound.transport import ACTION_DIM  # noqa: E402

SRC = Path(__file__).resolve().parents[1] / "src" / "vla_flow_robustness"


@dataclass(frozen=True)
class FakeObs:
    images: tuple

    @property
    def cameras(self):
        return [0, 1]


@dataclass(frozen=True)
class FakeContext:
    tensors: tuple

    @property
    def batch(self):
        return self.tensors[0].shape[0]


class FakeVLM:
    """c = tanh(W o): nonlinear, so its linearization at o and its exact change to o' are different numbers."""

    def __init__(self):
        g = torch.Generator().manual_seed(0)
        self.W = [torch.randn(5, 12, generator=g, dtype=torch.float64) for _ in range(2)]
        self.calls = 0

    def context(self, obs):
        self.calls += 1
        return FakeContext(tuple(torch.tanh(x.flatten(1) @ W.T) for x, W in zip(obs.images, self.W, strict=True)))


def test_context_tangent_is_the_vlm_jacobian_at_the_clean_observation():
    vlm = FakeVLM()
    g = torch.Generator().manual_seed(1)
    o = FakeObs(tuple(torch.randn(1, 3, 2, 2, generator=g, dtype=torch.float64) for _ in range(2)))
    o_prime = FakeObs(tuple(x + 0.8 * torch.randn(x.shape, generator=g, dtype=torch.float64) for x in o.images))
    dc_hat = context_tangent(vlm, o, image_tangent(o, o_prime))
    for x, x_prime, W, got in zip(o.images, o_prime.images, vlm.W, dc_hat, strict=True):
        pre = x.flatten(1) @ W.T
        jacobian = (1 - torch.tanh(pre) ** 2) * ((x_prime - x).flatten(1) @ W.T)          # J_VLM(o) Delta o
        exact = torch.tanh(x_prime.flatten(1) @ W.T) - torch.tanh(pre)                    # VLM(o') - VLM(o)
        assert torch.allclose(got, jacobian, atol=1e-12)
        assert not torch.allclose(got, exact, atol=1e-3)            # a linearization, not the perturbed forward pass
    assert vlm.calls == 1                                           # one evaluation, and it was at the clean o


class StepFlow:
    """v(z | c) = a_k tanh(z) A^T + c C^T: its state Jacobian a_k diag(1 - tanh(z)^2) A^T depends on the step k and on
    the state z, so a recursion that read either from the wrong place would not reproduce the reference."""

    N, dt = 4, -0.25

    def __init__(self, d, m):
        g = torch.Generator().manual_seed(2)
        self.A = 0.3 * torch.randn(d, d, generator=g, dtype=torch.float64)
        self.C = torch.randn(d, m, generator=g, dtype=torch.float64)

    def jacobian(self, z, k):
        """dv/dz at the flat state z [d]."""
        return (1 + k) * self.A * (1 - torch.tanh(z) ** 2)[None, :]

    def velocity_jvp(self, c, z, dz, k, dc=None):
        flat = torch.stack([self.jacobian(zi, k) @ di for zi, di in zip(z.flatten(1), dz.flatten(1), strict=True)])
        return None, (flat + (0 if dc is None else dc[0] @ self.C.T)).reshape(z.shape)


def test_apriori_run_is_the_first_order_recursion_driven_by_the_context_tangent():
    chunk, dim, m, draws = 3, ACTION_DIM, 5, 4
    flow = StepFlow(chunk * dim, m)
    g = torch.Generator().manual_seed(3)
    z = torch.randn(flow.N + 1, draws, chunk, dim, generator=g, dtype=torch.float64)
    dc_hat = (torch.randn(1, m, generator=g, dtype=torch.float64),)
    c = FakeContext((torch.zeros(2, m, dtype=torch.float64),))                          # batch 2: two chunks of draws
    got = apriori_run(flow, c, dc_hat, z).reshape(flow.N + 1, draws, -1)

    drive = flow.dt * (dc_hat[0] @ flow.C.T).numpy()[0]
    for i in range(draws):                                  # J^z_k = I + dt dv/dz at the clean state z_k of this draw
        J = [np.eye(chunk * dim) + flow.dt * flow.jacobian(z[k, i].flatten(), k).numpy() for k in range(flow.N)]
        want = first_order_trajectory(lambda k, x, J=J: J[k] @ x, [drive] * flow.N)
        assert np.allclose(got[:, i], want, atol=1e-12)


def test_the_row_of_a_direction_scales_with_its_size():
    """Row 0 is linear in Delta o, which is what lets run_apriori compute a direction once and scale it."""
    chunk, dim, m, draws = 2, ACTION_DIM, 4, 2
    flow = StepFlow(chunk * dim, m)
    g = torch.Generator().manual_seed(4)
    z = torch.randn(flow.N + 1, draws, chunk, dim, generator=g, dtype=torch.float64)
    c = FakeContext((torch.zeros(2, m, dtype=torch.float64),))
    unit = (torch.randn(1, m, generator=g, dtype=torch.float64),)
    assert np.allclose(apriori_run(flow, c, (0.03 * unit[0],), z), 0.03 * apriori_run(flow, c, unit, z), atol=1e-14)


def test_the_apriori_stage_never_names_the_perturbed_context():
    """The firewall, at the source: the a-priori modules may form o' - o but never a context of o'."""
    for path in (SRC / "frame_analysis" / "apriori.py", SRC / "scripts" / "run_apriori.py"):
        code = re.sub(r'""".*?"""', "", path.read_text(), flags=re.S)              # docstrings may mention it
        code = re.sub(r"#.*", "", code)
        assert "c_prime" not in code and "frame_context(policy, o_prime" not in code
        assert "context(o_prime" not in code


def test_forcing_norms_are_the_per_step_drive_of_eq40_and_the_full_state_first_order_norm():
    """`forcing_norms` supplies BOTH a-priori inputs of eq. 40 and nothing else tests it:

        forcing[k] = ||J^c_k Delta c-hat||   the drive of the headline envelope (record["forcing_norm"])
        first[k]   = ||delta_hat_k||         the row the refinement carries (record["first_order_norm"])

    Both are l2 norms of the FULL flow state -- the executed selector S enters the theorem only through tau and
    sigma -- so the padded channels must be inside these norms while `apriori_run` truncates them away."""
    chunk, dim, m, draws = 3, ACTION_DIM + 3, 5, 4               # dim > ACTION_DIM: full state != executed chunk
    flow = StepFlow(chunk * dim, m)
    g = torch.Generator().manual_seed(11)
    z = torch.randn(flow.N + 1, draws, chunk, dim, generator=g, dtype=torch.float64)
    dc_hat = (torch.randn(1, m, generator=g, dtype=torch.float64),)
    c = FakeContext((torch.zeros(2, m, dtype=torch.float64),))
    forcing, first = forcing_norms(flow, c, dc_hat, z)
    assert forcing.shape == (flow.N, draws) and first.shape == (flow.N + 1, draws)

    drive = flow.dt * (dc_hat[0] @ flow.C.T).numpy()[0]          # J^c_k Delta c-hat, the same at every step here
    assert np.allclose(forcing, np.linalg.norm(drive), atol=1e-12)
    states = apriori_states(flow, c, dc_hat, z).numpy().reshape(flow.N + 1, draws, -1)
    assert np.allclose(first, np.linalg.norm(states, axis=2), atol=1e-12)
    assert np.all(first[0] == 0)                                 # delta_hat_0 = 0

    for i in range(draws):                                       # and the trajectory is the reference recursion
        J = [np.eye(chunk * dim) + flow.dt * flow.jacobian(z[k, i].flatten(), k).numpy() for k in range(flow.N)]
        want = first_order_trajectory(lambda k, x, J=J: J[k] @ x, [drive] * flow.N)
        assert np.allclose(first[:, i], np.linalg.norm(want, axis=1), atol=1e-12)

    # the executed row of apriori_run is the ACTION_DIM prefix of the same states, so its norm is strictly smaller
    executed = apriori_run(flow, c, dc_hat, z)
    assert executed.shape == (flow.N + 1, draws, chunk, ACTION_DIM)
    assert np.all(np.linalg.norm(executed.reshape(flow.N + 1, draws, -1), axis=2)[1:] < first[1:])
