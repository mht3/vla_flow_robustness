"""Amplification of the clean flow's state Jacobians along the sampling trajectory.

The first-order recursion delta_hat_{k+1} = J^z_k delta_hat_k + J^c_k Delta c carries two effects: the drive
J^c_k Delta c, which the perturbation sets, and the homogeneous gain of the products T_{k,j} = J^z_{k-1} ... J^z_j,
which is a property of the clean trajectory alone. This module measures the second.

A tangent w is propagated through the clean Euler steps by one torch.func.jvp per step, w <- w + dt dv/dz w, so the
per-step norms are ||S T_{k,0} w|| for that direction, taken in the executed coordinates S the paper measures in,
so the numbers are comparable with the deviations of robustness_bound/transport. Nothing perturbed enters, so the
result is a-priori: before any observation is perturbed it says how far apart the draws are in how strongly the clean
flow amplifies a displacement, which is what decides whether the rms of the first-order term summarises its cloud.
"""

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..robustness_bound.transport import ACTION_DIM, N_EXEC


@torch.no_grad()
def tangent_gain(policy, c, z, w):
    """||S T_{k,0} w|| for k = 0..N, as [N+1, draws], propagating w [draws, chunk, 32] through the clean states z."""
    def pi_norm(x):
        return x[:, :N_EXEC, :ACTION_DIM].flatten(1).norm(dim=1)

    norms, d = [], w
    with sdpa_kernel(SDPBackend.MATH):
        for k in range(policy.N):
            norms.append(pi_norm(d))
            d = d + policy.dt * policy.velocity_jvp(c, z[k], d, k)[1]
    norms.append(pi_norm(d))
    return torch.stack(norms)


@torch.no_grad()
def batched_gain(policy, c, z, w):
    """tangent_gain over draws in batches of the context's batch size; z is [N+1, draws, chunk, 32] on the GPU.

    Draws are padded to a whole batch the way clouds.chunks pads them, so one context serves every chunk; the
    padding rows carry a zero tangent and are dropped from the result.
    """
    out = []
    for s in range(0, z.shape[1], c.batch):
        n = min(c.batch, z.shape[1] - s)
        pad = c.batch - n
        zb = z[:, s:s + n]
        wb = w[s:s + n]
        if pad:
            zb = torch.cat([zb, zb.new_zeros(zb.shape[0], pad, *zb.shape[2:])], 1)
            wb = torch.cat([wb, wb.new_zeros(pad, *wb.shape[1:])], 0)
        out.append(tangent_gain(policy, c, zb, wb)[:, :n].cpu())
    return torch.cat(out, 1).numpy()


def unit_tangents(policy, n, seed):
    """n random unit tangents [n, chunk, 32], the directions whose amplification is measured.

    They are unit in the full state, not in S, so the k = 0 row of tangent_gain is ||S w|| ~ 0.21 rather than 1:
    the gains are read as ratios along a trajectory, never as absolute amplification from 1.
    """
    w = policy.noise(n, seed)
    return w / w.flatten(1).norm(dim=1).view(-1, 1, 1)
