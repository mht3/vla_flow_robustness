"""The a-priori first-order term of the bound. Nothing here evaluates the policy at the perturbed observation.

Section 4.2 of the paper estimates the context displacement from the clean observation and the known image change,

    Delta c-hat = J_VLM Delta o,        J_VLM = d VLM / d o  at the clean o,

one forward-mode jvp through the vision-language backbone, and drives the first-order recursion with it along the
clean flow states:

    delta_prior_{k+1} = J^z_k delta_prior_k + J^c_k Delta c-hat,        delta_prior at k = 0 is 0.

This is row 0 of the nested first-order trajectories (stored as `delta_hat_prior`). Row 1 of
frame_analysis/flow_steps replaces Delta c-hat by the exact Delta c = VLM(o') - VLM(o), which needs the perturbed
forward pass, so the rows telescope into the channels of Section 4.4 at every flow step:

    row 1 - row 0 = sum_l T_{k,l+1} J^c_l e_c,      e_c = Delta c - Delta c-hat   (VLM linearization)
    row 2 - row 1 = sum_l T_{k,l+1} e^cc_l                                        (context curvature)
    delta - row 2 = sum_l T_{k,l+1} (e^zz_l + e^zc_l)                             (state curvature, mixed)

Row 0 is linear in Delta o. For a perturbation o' = o + s u along one direction u it is therefore s times the row of
u itself, exactly, for as long as the clip to [-1, 1] leaves o + s u alone, so the row of a direction is computed once
and scaled. o' - o is exact in float32 and differs from s u by the rounding of the addition (about 7e-6 for a whole
image and 3e-7 for a patch, at every s), which the scaled row omits: about 1% of the float32 floor of row 0.
"""

from dataclasses import replace

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..robustness_bound.transport import ACTION_DIM


def image_tangent(o, o_prime):
    """Delta o = o' - o as one tensor per camera slot of o: the only way o' may enter an a-priori quantity."""
    return tuple(o_prime.images[slot] - o.images[slot] for slot in o.cameras)


def context_tangent(policy, o, tangent):
    """Delta c-hat = J_VLM tangent in the layout of Context.tensors at batch 1; `tangent` holds one image per
    camera slot of o. The backbone is evaluated at the clean o alone."""
    cams = o.cameras

    def vlm(*images):
        slots = list(o.images)
        for slot, x in zip(cams, images, strict=True):
            slots[slot] = x
        return policy.context(replace(o, images=tuple(slots))).tensors

    with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
        return torch.func.jvp(vlm, tuple(o.images[slot] for slot in cams), tuple(tangent))[1]


@torch.no_grad()
def apriori_run(policy, c, dc_hat, z):
    """Row 0 [N+1, draws, chunk, ACTION_DIM] along the clean states z [N+1, draws, chunk, 32], float32 on the CPU.
    `dc_hat` is context_tangent's output; it is the same for every draw, so it is broadcast to the batch of c."""
    batch, dt = c.batch, policy.dt
    assert z.shape[1] % batch == 0, "number of draws must be a multiple of the batch"
    dc = tuple(t.expand(batch, *t.shape[1:]).contiguous() for t in dc_hat)
    out = []
    with sdpa_kernel(SDPBackend.MATH):
        for s in range(0, z.shape[1], batch):
            zb = z[:, s:s + batch]
            d = torch.zeros_like(zb[0])
            run = [d]
            for k in range(policy.N):
                d = d + dt * policy.velocity_jvp(c, zb[k], d, k, dc)[1]
                run.append(d)
            out.append(torch.stack(run)[..., :ACTION_DIM].cpu())
    return torch.cat(out, 1).numpy()


@torch.no_grad()
def apriori_states(policy, c, dc_hat, z):
    """Row 0 on the FULL 50 x 32 state, [N+1, draws, chunk, 32] on the GPU.

    apriori_run keeps only the executed action dims, but the joint direction of eq. 38 is the whole flow state, so
    the a-priori substitute for the realized delta_k needs every channel. Same recursion, no truncation.
    """
    batch, dt = c.batch, policy.dt
    assert z.shape[1] % batch == 0, "number of draws must be a multiple of the batch"
    dc = tuple(t.expand(batch, *t.shape[1:]).contiguous() for t in dc_hat)
    out = []
    with sdpa_kernel(SDPBackend.MATH):
        for s in range(0, z.shape[1], batch):
            zb = z[:, s:s + batch]
            d = torch.zeros_like(zb[0])
            run = [d]
            for k in range(policy.N):
                d = d + dt * policy.velocity_jvp(c, zb[k], d, k, dc)[1]
                run.append(d)
            out.append(torch.stack(run))
    return torch.cat(out, 1)


@torch.no_grad()
def forcing_norms(policy, c, dc_hat, z):
    """||J^c_k Delta c-hat||_2 over the full flow state, [N, draws], and ||delta_hat_k||_2 over the full flow state,
    [N+1, draws], of the first-order trajectory the context tangent drives (row 0 for Delta c-hat, row 1 for the
    exact Delta c): the second is what the envelope of the bound carries per draw."""
    batch, dt = c.batch, policy.dt
    assert z.shape[1] % batch == 0, "number of draws must be a multiple of the batch"
    dc = tuple(t.expand(batch, *t.shape[1:]).contiguous() for t in dc_hat)
    forcing, first = [], []
    with sdpa_kernel(SDPBackend.MATH):
        for s in range(0, z.shape[1], batch):
            zb = z[:, s:s + batch]
            d = torch.zeros_like(zb[0])
            g, norms = [], [d.flatten(1).norm(dim=1)]
            for k in range(policy.N):
                g.append((dt * policy.velocity_jvp(c, zb[k], torch.zeros_like(d), k, dc)[1]).flatten(1).norm(dim=1))
                d = d + dt * policy.velocity_jvp(c, zb[k], d, k, dc)[1]
                norms.append(d.flatten(1).norm(dim=1))
            forcing.append(torch.stack(g).cpu())
            first.append(torch.stack(norms).cpu())
    return torch.cat(forcing, 1).numpy(), torch.cat(first, 1).numpy()
