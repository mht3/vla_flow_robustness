"""Hessian responses on the policy: nested jvp against a central difference of jvps, the (D) constants scale free
in the tangent, the backbone's curvature on its ladder, and a short (U) iteration."""

import numpy as np
import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

pytestmark = [pytest.mark.gpu, pytest.mark.sim, pytest.mark.slow]
B, K = 4, 5


@pytest.fixture(scope="module")
def setup(checkpoint):
    from vla_flow_robustness.frame_analysis.clouds import frame_context
    from vla_flow_robustness.frame_analysis.frame import FrameScene, StudyFrame
    from vla_flow_robustness.models import exact_numerics, load_policy

    exact_numerics()
    policy = load_policy(checkpoint)
    scene = FrameScene(StudyFrame.load())
    o = policy.observe(scene.batch(scene.render()))
    scene.close()
    c = frame_context(policy, o, B)
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        z, _ = policy.sample(c, policy.noise(B, 0))
    return policy, o, c, z


def test_hessian_response_matches_central_difference(setup):
    from vla_flow_robustness.frame_analysis.curvature import hessian_response

    policy, o, c, z = setup
    gen = torch.Generator(device=z.device).manual_seed(1)
    dz = torch.randn(z[K].shape, device=z.device, generator=gen)
    dc = tuple(torch.randn(t.shape, device=t.device, generator=gen) for t in c.tensors)
    with sdpa_kernel(SDPBackend.MATH):
        h_zz = hessian_response(policy, c, z[K], K, (dz, None))
        h_zc = hessian_response(policy, c, z[K], K, (dz, None), (None, dc))
        eps = 1e-2
        zero = torch.zeros_like(dz)
        fd_zz = (policy.velocity_jvp(c, z[K] + eps * dz, dz, K)[1] - policy.velocity_jvp(c, z[K] - eps * dz, dz, K)[1]) / (2 * eps)
        fd_zc = (policy.velocity_jvp(c, z[K] + eps * dz, zero, K, dc)[1] - policy.velocity_jvp(c, z[K] - eps * dz, zero, K, dc)[1]) / (2 * eps)
    for h, fd in ((h_zz, fd_zz), (h_zc, fd_zc)):        # v = -u: the response of u is minus the difference of v's jvps
        rel = (h + fd).flatten(1).norm(dim=1) / h.flatten(1).norm(dim=1)
        assert float(rel.max()) < 0.05, rel


def test_directional_constants_are_scale_free_and_row_0_scales(setup):
    from vla_flow_robustness.frame_analysis.curvature import directional_flow_constants

    policy, o, c, z = setup
    gen = torch.Generator(device=z.device).manual_seed(2)
    dc = tuple(torch.randn(t.shape, device=t.device, generator=gen)[:1] for t in c.tensors)
    one = directional_flow_constants(policy, c, z, dc)
    two = directional_flow_constants(policy, c, z, tuple(3 * t for t in dc))
    for key in ("M_zz", "M_zc", "M_cc"):
        assert one[key].shape == (policy.N, B) and np.allclose(one[key], two[key], rtol=1e-3, atol=0)
        assert np.all(one[key][1:] > 0)
    assert np.all(one["M_zz"][0] == 0) and np.all(one["M_zc"][0] == 0)         # no direction at k = 0
    assert one["first_order_norm"].shape == (policy.N + 1, B)
    assert np.allclose(two["first_order_norm"], 3 * one["first_order_norm"], rtol=1e-4)


def test_vlm_curvature_ladder_and_uniform_constants_run(setup):
    from vla_flow_robustness.frame_analysis.conditions import flow_step_condition
    from vla_flow_robustness.frame_analysis.curvature import uniform_flow_constants, vlm_curvature
    from vla_flow_robustness.frame_analysis.frame import FrameScene, StudyFrame
    from vla_flow_robustness.perturbations.image_direction import family_direction

    policy, o, c, z = setup
    scene = FrameScene(StudyFrame.load())
    clean = scene.render()
    o_ref = policy.observe(scene.batch(scene.perturbed(clean, flow_step_condition("brightness", 0.1))))
    scene.close()
    u = family_direction(o, o_ref)
    with torch.no_grad():
        c1 = policy.context(o)
    got = vlm_curvature(policy, o, tuple(u[slot] for slot in o.cameras), c1, eps_ladder=(0.5, 1.0, 2.0))
    assert got["M_VLM"] > 0 and got["gap"] < 0.5 and len(got["ladder"]) == 3
    uni = uniform_flow_constants(policy, c, z[:, :B], iters=2, inner=2)
    for key in ("M_zz", "M_cc", "M_zc"):
        assert uni[key].shape == (policy.N, B) and np.all(uni[key] > 0)
