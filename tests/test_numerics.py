import numpy as np
import pytest
import torch

from vla_flow_robustness.numerics import hessian_direction, power_iteration


def test_power_matches_svd_and_handles_zero_operator():
    a = torch.tensor([[2., 1., -1.], [0., 3., 1.]], dtype=torch.float64)
    x = torch.tensor([[1., 2., 3.], [-2., 3., 1.]], dtype=torch.float64)
    actual = power_iteration(lambda v: v @ a.T, lambda v: v @ a, x, iterations=80)
    np.testing.assert_allclose(actual, torch.linalg.svdvals(a)[0], rtol=1e-10)
    zero = power_iteration(lambda v: torch.zeros_like(v), lambda v: v, x)
    assert torch.equal(zero, torch.zeros(2, dtype=torch.float64))
    with pytest.raises(ValueError):
        power_iteration(lambda v: v, lambda v: v, x, iterations=0)


def test_hessian_includes_mixed_state_context_terms():
    x, c = torch.tensor([2.]), torch.tensor([3.])
    dx, dc = torch.tensor([0.4]), torch.tensor([0.7])
    result = hessian_direction(lambda z, t: z*z + 3*z*t + 2*t*t, (x, c), (dx, dc))
    torch.testing.assert_close(result, 2*dx*dx + 6*dx*dc + 4*dc*dc)
