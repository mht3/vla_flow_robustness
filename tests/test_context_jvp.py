"""The context JVP of the velocity, dv/dc Delta c: a central difference in c, and linearity in the (z, c) tangent."""

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

pytestmark = [pytest.mark.gpu, pytest.mark.sim, pytest.mark.slow]
B, K = 16, 3


def test_context_jvp_matches_central_difference(checkpoint):
    from vla_flow_robustness.frame_analysis.clouds import frame_context
    from vla_flow_robustness.frame_analysis.conditions import flow_step_condition
    from vla_flow_robustness.frame_analysis.frame import FrameScene, StudyFrame
    from vla_flow_robustness.models import exact_numerics, load_policy

    exact_numerics()
    policy = load_policy(checkpoint)
    scene = FrameScene(StudyFrame.load())
    clean = scene.render()
    o = policy.observe(scene.batch(clean))
    o_prime = policy.observe(scene.batch(scene.perturbed(clean, flow_step_condition("brightness", 0.4))))
    scene.close()
    c, c_prime = frame_context(policy, o, B), frame_context(policy, o_prime, B)
    dc = c.change(c_prime)

    def v_at(eps):
        return policy.velocity(c.with_tensors(tuple(a + eps * d for a, d in zip(c.tensors, dc, strict=True))), z, K)

    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        z = policy.noise(B, 2)
        for k in range(K):
            z = policy.step(c, z, k)
        v, dv = policy.velocity_jvp(c, z, torch.zeros_like(z), K, dc)
        assert torch.equal(v, policy.velocity(c, z, K))
        dz = 0.1 * policy.noise(B, 5)
        both = policy.velocity_jvp(c, z, dz, K, dc)[1]
        state = policy.velocity_jvp(c, z, dz, K)[1]
        linear = float((both - state - dv).norm() / both.norm())
        central = [(v_at(eps) - v_at(-eps)) / (2 * eps) for eps in (0.5, 0.25)]
        richardson = (4 * central[1] - central[0]) / 3
    rel = float((richardson - dv).norm() / dv.norm())
    assert rel < 3e-4, rel         # float32 rounding floor: |dv| is ~1% of |v|
    assert linear < 1e-5, linear
