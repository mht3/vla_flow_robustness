"""Hessian responses on the policy (paper draft 15): the nested jvp against a central difference of jvps, the joint
directional constant of eq. 38, the joint worst-case ball, and the backbone's curvature on its eps ladder.

The tests below the GPU block run on the CPU against a stub whose velocity field is an analytic polynomial, so the
value joint_flow_curvature must return, and the one-step residual eqs. 47-49 bound, are both known in closed form.
That is the only way to check the CHAIN rather than the pieces: on the real policy there is nothing to compare the
constant with.
"""

import numpy as np
import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

ON_GPU = [pytest.mark.gpu, pytest.mark.sim, pytest.mark.slow]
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


@pytest.mark.gpu
@pytest.mark.sim
@pytest.mark.slow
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


@pytest.mark.gpu
@pytest.mark.sim
@pytest.mark.slow
def test_joint_response_reduces_to_each_block(setup):
    """grad^2 u[v, v] with one block of the tangent zeroed is that block's own response.

    This is what makes eq. 38 ONE constant rather than three: the joint response already contains H_zz, H_cc and
    the mixed term, so zeroing a block must recover the corresponding per-block response exactly.
    """
    from vla_flow_robustness.frame_analysis.curvature import hessian_response, row_norm

    policy, o, c, z = setup
    gen = torch.Generator(device=z.device).manual_seed(3)
    dz = torch.randn(z[K].shape, device=z.device, generator=gen)
    dc = tuple(torch.randn(t.shape, device=t.device, generator=gen) for t in c.tensors)
    zeros = tuple(torch.zeros_like(t) for t in c.tensors)
    with sdpa_kernel(SDPBackend.MATH):
        joint_z = hessian_response(policy, c, z[K], K, (dz, zeros))
        only_z = hessian_response(policy, c, z[K], K, (dz, None))
        joint_c = hessian_response(policy, c, z[K], K, (torch.zeros_like(dz), dc))
        only_c = hessian_response(policy, c, z[K], K, (None, dc))
    for a, b in ((joint_z, only_z), (joint_c, only_c)):
        rel = (a - b).flatten(1).norm(dim=1) / b.flatten(1).norm(dim=1).clamp_min(1e-30)
        assert float(rel.max()) < 1e-5, rel
    # and the joint response of both blocks is NOT the sum of the two: the mixed term is the difference
    with sdpa_kernel(SDPBackend.MATH):
        both = hessian_response(policy, c, z[K], K, (dz, dc))
    mixed = both - only_z - only_c
    assert float(row_norm(mixed).max()) > 0


@pytest.mark.gpu
@pytest.mark.sim
@pytest.mark.slow
def test_joint_flow_curvature_shape_and_zero_perturbation(setup):
    """M_{k,v_k} of eq. 38 is [N, draws], non-negative, and the s grid is a max (denser can only raise it)."""
    from vla_flow_robustness.frame_analysis.curvature import joint_flow_curvature

    policy, o, c, z = setup
    gen = torch.Generator(device=z.device).manual_seed(4)
    dc = tuple(torch.randn(t.shape, device=t.device, generator=gen)[:1] * 1e-2 for t in c.tensors)
    delta = torch.randn(z.shape, device=z.device, generator=gen) * 1e-3
    coarse = joint_flow_curvature(policy, c, z, delta, dc, s_grid=(0.0,))
    fine = joint_flow_curvature(policy, c, z, delta, dc, s_grid=(0.0, 0.5, 1.0))
    assert coarse.shape == (policy.N, B) and np.all(coarse >= 0)
    assert np.all(fine >= coarse - 1e-12)          # a superset grid can only raise a max


@pytest.mark.gpu
@pytest.mark.sim
@pytest.mark.slow
def test_ball_is_at_least_the_directional_constant(setup):
    """The sup over all unit joint directions is >= the response along any particular one."""
    from vla_flow_robustness.frame_analysis.curvature import ball_flow_curvature, joint_flow_curvature

    policy, o, c, z = setup
    gen = torch.Generator(device=z.device).manual_seed(5)
    dc = tuple(torch.randn(t.shape, device=t.device, generator=gen)[:1] * 1e-2 for t in c.tensors)
    delta = torch.randn(z.shape, device=z.device, generator=gen) * 1e-3
    direct = joint_flow_curvature(policy, c, z, delta, dc, s_grid=(0.0,))
    ball = ball_flow_curvature(policy, c, z, iters=2, inner=2)
    assert ball.shape == (policy.N, B) and np.all(ball > 0)
    # the power method is approached FROM BELOW, so this can fail if it under-converges badly; a generous margin
    assert np.all(ball >= 0.5 * direct), (ball.min(), direct.max())


@pytest.mark.gpu
@pytest.mark.sim
@pytest.mark.slow
def test_vlm_curvature_ladder(setup):
    from vla_flow_robustness.frame_analysis.conditions import flow_step_condition
    from vla_flow_robustness.frame_analysis.curvature import vlm_curvature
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


# ---------------------------------------------------------------------------------------------------------------
# CPU: the same code against an analytic polynomial velocity field.
#
# On the real policy nothing says what grad^2 u IS, so every GPU test above can only check an internal consistency
# (a finite difference of the same jvps, a block reduction, a shape). The stub below has a velocity whose second
# derivative is known in closed form and whose Taylor remainder is exact, so it pins down the two claims the paper
# actually rests on:
#   * joint_flow_curvature returns || grad^2 u(x_k + s Dx_k)[v_k, v_k] || for the JOINT unit direction, and
#   * eq. 47-49, ||e_k|| <= (h/2) M_flow[k] (||delta_k||^2 + ||Delta c||^2), holds -- and where it does not.
# ---------------------------------------------------------------------------------------------------------------

from dataclasses import dataclass  # noqa: E402

SB, ST, SH, SD, SCHUNK, SCD, SN = 3, 6, 2, 4, 5, 3, 4      # draws, tokens, heads, head dim, chunk, state dim, steps
SVALID = 4                                                  # valid prefix tokens; the rest are padding


@dataclass(frozen=True)
class StubContext:
    """The Context surface joint_flow_curvature / hessian_response use: batch, pad, tensors, with_tensors."""

    tensors_: tuple
    pad: torch.Tensor

    @property
    def batch(self):
        return self.pad.shape[0]

    @property
    def tensors(self):
        return self.tensors_

    def with_tensors(self, tensors):
        return StubContext(tuple(tensors), self.pad)


class StubPolicy:
    """v(c, z, k) = A_k z + alpha/2 z*z + beta z*s(c) + gamma/2 s(c)^2, with s(c) linear in the VALID tokens.

    u = -v, so   grad^2 u[(dz, dc), (dz, dc)] = -(alpha dz*dz + 2 beta dz*s(dc) + gamma s(dc)^2),
    constant in the primal point -- a quadratic field, for which the one-step residual of the Euler map is EXACTLY
    (h/2) grad^2 u[Dx, Dx] and eq. 47-49 is an equality when the grid sees the (constant) curvature.
    """

    N = SN

    def __init__(self, seed=0, alpha=0.7, beta=0.35, gamma=0.9, bump=0.0):
        g = torch.Generator().manual_seed(seed)
        self.dt = -1.0 / self.N
        self.alpha, self.beta, self.gamma, self.bump = alpha, beta, gamma, bump
        self.A = [torch.randn(SCD, SCD, generator=g) * 0.1 for _ in range(self.N)]
        self.keep = torch.zeros(ST)
        self.keep[:SVALID] = 1

    def s(self, c):
        """A [B, 1, 1] summary of the context, linear and reading the VALID tokens only."""
        tot = 0
        for i, t in enumerate(c.tensors):
            tot = tot + (i + 1) * (t * self.keep.view(1, 1, -1, 1)).flatten(1).sum(1)
        return tot.view(-1, 1, 1)

    def velocity(self, c, z, k):
        sc = self.s(c)
        out = z @ self.A[k] + 0.5 * self.alpha * z * z + self.beta * z * sc + 0.5 * self.gamma * sc * sc
        if self.bump:      # a curvature that oscillates along the segment, zero at every multiple of 1/4
            out = out + self.bump * torch.cos(8 * torch.pi * sc) * torch.ones_like(z)
        return out

    def velocity_jvp(self, c, z, dz, k, dc=None):
        dc = tuple(torch.zeros_like(t) for t in c.tensors) if dc is None else dc
        return torch.func.jvp(lambda t, x: self.velocity(c.with_tensors(t), x, k), (c.tensors, z), (dc, dz))

    def step(self, c, z, k):
        return z + self.dt * self.velocity(c, z, k)


def stub(seed=0, **kw):
    """(policy, clean context, clean trajectory z [N+1, draws, chunk, CD], context displacement Delta c)."""
    g = torch.Generator().manual_seed(seed + 100)
    pad = torch.zeros(SB, ST)
    pad[:, :SVALID] = 1
    c = StubContext(tuple(torch.randn(SB, SH, ST, SD, generator=g) for _ in range(4)), pad)
    p = StubPolicy(seed, **kw)
    dc1 = tuple(torch.randn(1, SH, ST, SD, generator=g) * 0.02 for _ in c.tensors)
    dc = tuple(t.expand(SB, *t.shape[1:]).contiguous() for t in dc1)
    z = [torch.randn(SB, SCHUNK, SCD, generator=g) * 0.3]
    for k in range(p.N):
        z.append(p.step(c, z[-1], k))
    return p, c, torch.stack(z), dc


def stub_trajectories(p, c, z, dc):
    """The perturbed run under c + Delta c, delta_k = z'_k - z_k, and the exact one-step residual e_k."""
    c_prime = c.with_tensors(tuple(a + b for a, b in zip(c.tensors, dc, strict=True)))
    zp = [z[0]]
    for k in range(p.N):
        zp.append(p.step(c_prime, zp[-1], k))
    zp = torch.stack(zp)
    delta = zp - z
    e = []
    for k in range(p.N):
        v_c = p.velocity(c, z[k], k)
        jz = p.velocity_jvp(c, z[k], delta[k], k)[1]
        jc = p.velocity_jvp(c, z[k], torch.zeros_like(z[k]), k, dc)[1]
        e.append(p.dt * (p.velocity(c_prime, zp[k], k) - v_c - jz - jc))
    return delta, torch.stack(e)


def test_joint_flow_curvature_is_the_analytic_hessian_response():
    """M_{k,v_k} equals || grad^2 u[v_k, v_k] || in closed form, for the JOINT unit direction of eq. 38."""
    from vla_flow_robustness.frame_analysis.curvature import joint_flow_curvature, masked_context, row_norm

    p, c, z, dc = stub()
    delta, _ = stub_trajectories(p, c, z, dc)
    M = joint_flow_curvature(p, c, z, delta, dc, s_grid=(0.0, 0.5, 1.0))
    assert M.shape == (p.N, SB)

    w = masked_context(c, dc)
    dc_norm = row_norm(w)[:1]
    for k in range(p.N):
        scale = torch.sqrt(row_norm(delta[k]) ** 2 + dc_norm**2).float()
        v_z = delta[k] / scale.view(-1, 1, 1)
        v_c = tuple(t / scale.view(-1, 1, 1, 1) for t in w)
        s_vc = p.s(StubContext(v_c, c.pad))
        want = torch.linalg.vector_norm(
            (p.alpha * v_z * v_z + 2 * p.beta * v_z * s_vc + p.gamma * s_vc * s_vc).flatten(1), dim=1)
        assert np.allclose(M[k], want.numpy(), rtol=2e-3, atol=1e-12), (k, M[k], want)


def test_quadratic_residual_saturates_the_eq_47_bound():
    """For a quadratic field eq. 47-49 is an EQUALITY: the ratio must be 1, not merely >= 1.

    This is the end-to-end check of the claim the whole flow slack rests on -- the measured one-step residual
    against (h/2) M_flow[k] (||delta_k||^2 + ||Delta c||^2) -- on the one field where the answer is known.
    """
    from vla_flow_robustness.frame_analysis.curvature import joint_flow_curvature, masked_context, row_norm

    p, c, z, dc = stub()
    delta, e = stub_trajectories(p, c, z, dc)
    M = joint_flow_curvature(p, c, z, delta, dc, s_grid=(0.0, 0.5, 1.0))
    h = 1.0 / p.N
    dc_norm = float(row_norm(masked_context(c, dc))[0])
    for k in range(p.N):
        n_e = torch.linalg.vector_norm(e[k].flatten(1), dim=1).numpy()
        n_d = torch.linalg.vector_norm(delta[k].flatten(1), dim=1).numpy()
        claim = h / 2 * M[k] * (n_d**2 + dc_norm**2)
        assert np.all(n_e > 0), (k, n_e)
        assert np.allclose(claim / n_e, 1.0, rtol=5e-3), (k, claim / n_e)


def test_joint_curvature_ignores_the_padded_prefix_tokens():
    """masked_context must both zero the padding AND set the ||Delta c|| the direction is normalised by.

    If the two disagreed -- the unit direction masked but the norm it is multiplied by unmasked, or the reverse --
    the constant would be reported in one scale and used in another. Junk in the padded tokens must move nothing.
    """
    from vla_flow_robustness.frame_analysis.curvature import joint_flow_curvature, masked_context, row_norm

    p, c, z, dc = stub()
    delta, _ = stub_trajectories(p, c, z, dc)
    junk = tuple(d + 50.0 * (1 - p.keep.view(1, 1, -1, 1)) * torch.randn_like(d) for d in dc)
    assert not torch.allclose(junk[0], dc[0])
    assert torch.allclose(masked_context(c, junk)[0], masked_context(c, dc)[0], atol=1e-6)
    assert float(row_norm(masked_context(c, junk))[0]) == pytest.approx(float(row_norm(masked_context(c, dc))[0]))
    assert float(row_norm(junk)[0]) > 2 * float(row_norm(masked_context(c, dc))[0])     # the junk is large
    clean = joint_flow_curvature(p, c, z, delta, dc, s_grid=(0.0, 0.5, 1.0))
    dirty = joint_flow_curvature(p, c, z, delta, junk, s_grid=(0.0, 0.5, 1.0))
    assert np.allclose(clean, dirty, rtol=1e-4), (clean, dirty)


def stub_oscillating(s0=1 / 16, ds=0.5, bump=1.0, seed=0):
    """A stub whose only curvature oscillates along the segment and VANISHES at every point of S_GRID.

    The velocity's context dependence is B cos(8 pi s(c)), so d^2 v / d s(c)^2 = -(8 pi)^2 B cos(8 pi s(c)). The
    context is built so that s(c) = 1/16 and s(Delta c) = 1/2, i.e. the phase runs 8 pi (1/16 + s/2) = pi/2 + 4 pi s
    along the segment: zero at s = 0, 1/4, 1/2, 3/4, 1 and full amplitude in between. Nothing else is curved.
    """
    g = torch.Generator().manual_seed(seed + 200)
    pad = torch.zeros(SB, ST)
    pad[:, :SVALID] = 1
    per_tensor = SH * SVALID * SD                                    # entries s() sums per tensor and row
    weight = sum((i + 1) for i in range(4)) * per_tensor              # s(constant a) = weight * a
    c = StubContext(tuple(torch.full((SB, SH, ST, SD), s0 / weight) for _ in range(4)), pad)
    p = StubPolicy(seed, alpha=0.0, beta=0.0, gamma=0.0, bump=bump)
    assert torch.allclose(p.s(c), torch.full((SB, 1, 1), float(s0)), atol=1e-6)
    dc = tuple(torch.full((SB, SH, ST, SD), ds / weight) for _ in c.tensors)
    assert torch.allclose(p.s(StubContext(dc, pad)), torch.full((SB, 1, 1), float(ds)), atol=1e-6)
    z = [torch.randn(SB, SCHUNK, SCD, generator=g) * 0.3]
    for k in range(p.N):
        z.append(p.step(c, z[-1], k))
    return p, c, torch.stack(z), dc


def test_s_grid_is_not_a_supremum_and_eq_47_is_then_violated():
    """S_GRID = (0, .25, .5, .75, 1) is a five-point MAX, not the sup of eq. 38, and the gap is not benign.

    On a field whose curvature vanishes at exactly those five points and is full amplitude between them, the grid
    reports M_flow = 0 while the Taylor remainder the constant is supposed to bound is not zero, so
    ||e_k|| <= (h/2) M_flow[k] (||delta_k||^2 + ||Delta c||^2) FAILS outright. Nothing in the pipeline detects it:
    the grid is the only evidence the constant is a supremum, and a coarse grid is silently an under-estimate.

    This records a documented limitation of the shipped S_GRID, not a regression. If the grid is replaced by a
    certified bound (or by an adaptive search), this test should be updated to assert the bound instead.
    """
    from vla_flow_robustness.frame_analysis.curvature import S_GRID, joint_flow_curvature, masked_context, row_norm

    p, c, z, dc = stub_oscillating()
    delta, e = stub_trajectories(p, c, z, dc)
    h = 1.0 / p.N
    dc_norm = float(row_norm(masked_context(c, dc))[0])
    coarse = joint_flow_curvature(p, c, z, delta, dc, s_grid=S_GRID)
    dense = joint_flow_curvature(p, c, z, delta, dc, s_grid=tuple(np.linspace(0, 1, 81).round(6).tolist()))
    assert np.all(dense >= coarse - 1e-9)
    assert coarse.max() < 1e-3 * dense.max(), (coarse.max(), dense.max())      # the grid sees essentially nothing

    violated = []
    for k in range(p.N):
        n_e = torch.linalg.vector_norm(e[k].flatten(1), dim=1).numpy()
        n_d = torch.linalg.vector_norm(delta[k].flatten(1), dim=1).numpy()
        claim = h / 2 * coarse[k] * (n_d**2 + dc_norm**2)
        violated.append(float(np.min(claim / np.maximum(n_e, 1e-300))))
    assert min(violated) < 1.0, violated          # a ratio below 1 IS a violation of the claimed inequality
    # and the dense grid repairs it here, which is the point: the constant is only as good as the grid
    repaired = []
    for k in range(p.N):
        n_e = torch.linalg.vector_norm(e[k].flatten(1), dim=1).numpy()
        n_d = torch.linalg.vector_norm(delta[k].flatten(1), dim=1).numpy()
        repaired.append(float(np.min(h / 2 * dense[k] * (n_d**2 + dc_norm**2) / np.maximum(n_e, 1e-300))))
    assert min(repaired) >= 1.0, repaired
