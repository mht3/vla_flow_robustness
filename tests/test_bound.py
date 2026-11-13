from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vla_flow_robustness.bound import LinearizedFlow, Settings, estimate_bound, operator_norms, sample_actions


@dataclass
class Context:
    tensors: tuple

    @property
    def batch(self):
        return self.tensors[0].shape[0]

    def with_tensors(self, ts):
        return Context(ts)

    def replicate(self, n):
        return Context(tuple(t.expand(n, *t.shape[1:]) for t in self.tensors))


class ToyPolicy:
    N, dt = 3, -1 / 3

    def __init__(self, quadratic):
        self.quadratic = quadratic

    def velocity(self, c, z, k):
        return 0.6 * z + c.tensors[0] + self.quadratic * c.tensors[0]**2

    def velocity_jvp(self, c, z, dz, k, dc):
        return torch.func.jvp(lambda x, ts: self.velocity(c.with_tensors(ts), x, k), (z, c.tensors), (dz, dc))

    def step(self, c, z, k):
        return z + self.dt * self.velocity(c, z, k)

    def sample(self, c, z):
        states = [z]
        for k in range(self.N):
            z = self.step(c, z, k)
            states.append(z)
        return torch.stack(states), None


def config(**kwargs):
    return Settings(flow_steps=3, action_steps=1, action_dim=1, first_order_draws=7,
                    curvature_draws=3, empirical_draws=7, batch_size=2, power_iterations=20,
                    directions=4, interpolation_points=3, **kwargs)


@pytest.mark.parametrize("quadratic", [0., 0.4])
def test_bound_matches_exact_affine_and_quadratic_context_response(quadratic):
    policy = ToyPolicy(quadratic)
    c = Context((torch.full((1, 1, 1), 0.3, dtype=torch.float64),))
    dc = (torch.full_like(c.tensors[0], 0.1),)
    noise = torch.randn(7, 2, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(9))
    settings = config()
    result = estimate_bound(policy, c, dc, noise, settings)
    changed = Context((c.tensors[0] + dc[0],))
    difference = sample_actions(policy, changed, noise, settings) - sample_actions(policy, c, noise, settings)
    expected = float(np.sqrt(np.mean(difference**2)))
    # The curvature uses the full 2x2 state norm before output projection,
    # so its norm bound is twice the selected-coordinate nonlinear response.
    amplification = (1 - 0.8**3) / 0.6
    expected_bound = ((1 + 0.6 * quadratic) * 0.1 + 2 * quadratic * 0.1**2) * amplification
    np.testing.assert_allclose(result["bound"], expected_bound, atol=1e-12)
    assert result["bound"] >= expected - 1e-12
    assert result["curvature"].shape == (3, 3)
    np.testing.assert_allclose(result["curvature"], 4 * quadratic * 0.1**2, atol=1e-12)
    np.testing.assert_allclose(result["residual_bound"], result["nonlinear"], atol=1e-12)
    assert result["first_order_samples"].shape == (7, 1)


def test_identity_context_and_batch_size_do_not_change_result():
    policy = ToyPolicy(0.4)
    c = Context((torch.ones(1, 1, 1, dtype=torch.float64),))
    noise = torch.randn(7, 2, 2, dtype=torch.float64)
    dc = (torch.zeros_like(c.tensors[0]),)
    result = estimate_bound(policy, c, dc, noise, config())
    assert result["bound"] == result["residual_bound"] == 0
    assert np.count_nonzero(result["radii"]) == 0
    dc = (c.tensors[0] * 0.1,)
    a = estimate_bound(policy, c, dc, noise, config())
    b = estimate_bound(policy, c, dc, noise, replace(config(), batch_size=4))
    np.testing.assert_allclose(a["bound"], b["bound"], atol=1e-12)


def test_propagation_order_and_executed_coordinate_selection():
    matrices = torch.tensor([[[2., 1.], [0., 1.]], [[1., 0.], [1., 3.]], [[2., -1.], [0., 1.]]], dtype=torch.float64)
    policy = SimpleNamespace(N=3, step=lambda c, z, k: z @ matrices[k].T)
    trajectory = torch.ones(4, 1, 1, 2, dtype=torch.float64)
    flow = LinearizedFlow(policy, None, trajectory)
    a, tau = operator_norms(flow, config())
    np.testing.assert_allclose(a[:, 0], torch.linalg.svdvals(matrices)[:, 0], rtol=1e-6)
    expected = [torch.linalg.vector_norm((matrices[2] @ matrices[1])[0]),
                torch.linalg.vector_norm(matrices[2][0]), torch.tensor(1.)]
    np.testing.assert_allclose(tau[:, 0], expected, rtol=1e-6)


def test_paper_presets_and_invalid_budgets():
    assert Settings.preset("libero_spatial").directions == 6
    assert Settings.preset("libero_object").interpolation_points == 5
    droid = Settings.preset("droid")
    assert (droid.action_steps, droid.action_dim, droid.power_iterations) == (15, 8, 100)
    with pytest.raises(ValueError):
        Settings(curvature_draws=129)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cache_preserves_every_bound_output_and_reuses_clean_work(dtype):
    from unittest.mock import patch

    from vla_flow_robustness import bound
    from vla_flow_robustness.bound import CleanCache

    policy = ToyPolicy(0.4)
    c = Context((torch.full((1, 1, 1), 0.3, dtype=dtype),))
    noise = torch.randn(7, 2, 2, dtype=dtype, generator=torch.Generator().manual_seed(9))
    settings = config()
    changes = [(torch.full_like(c.tensors[0], size),) for size in (0.1, 0.2, 0.)]
    expected = [estimate_bound(policy, c, dc, noise, settings) for dc in changes]
    cache = CleanCache(policy, c, noise, settings)
    with patch.object(policy, "sample", wraps=policy.sample) as samples, \
            patch.object(bound, "operator_norms", wraps=bound.operator_norms) as norms:
        for dc, reference in zip(changes, expected, strict=True):
            actual = estimate_bound(policy, c, dc, noise, settings, clean_cache=cache)
            for key in reference:
                np.testing.assert_array_equal(actual[key], reference[key], err_msg=key)
            # Seven draws, batches of two, split at the third curvature draw.
            assert samples.call_count == 5
            assert norms.call_count == 2


@pytest.mark.parametrize("changed", ["policy", "context", "noise", "settings", "dtype"])
def test_cache_rejects_different_inputs(changed):
    from vla_flow_robustness.bound import CleanCache

    policy = ToyPolicy(0.4)
    c = Context((torch.ones(1, 1, 1),))
    noise = torch.ones(7, 2, 2)
    settings = config()
    cache = CleanCache(policy, c, noise, settings)
    if changed == "policy":
        policy = ToyPolicy(0.2)
    elif changed == "context":
        c = Context((c.tensors[0] + 1,))
    elif changed == "noise":
        noise.add_(1)  # In-place edits must not silently change the cache's noise snapshot.
    elif changed == "settings":
        settings = replace(settings, batch_size=4)
    else:
        noise = noise.double()
    with pytest.raises(ValueError, match="CleanCache"):
        estimate_bound(policy, c, (c.tensors[0] * 0.1,), noise, settings, clean_cache=cache)
