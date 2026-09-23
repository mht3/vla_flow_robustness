"""The one-step recursion measured on the policy: clean and perturbed runs and three first-order trajectories.

For shared noise z_0 and contexts c = VLM(o), c' = VLM(o') = c + Delta c:
    z_k, v_k       clean trajectory and the checkpoint's velocity along it
    z'_k           perturbed trajectory
    v'_k           perturbed velocity at the clean states, so phi_k = psi_k(z_k | c') - psi_k(z_k | c) = dt (v'_k - v_k)
    delta_hat_r    first-order trajectories (delta_hat_0 = 0), each step applied by one torch.func.jvp:
        row 1  J^z_k delta_hat + J^c_k Delta c    the exact-Delta-c row 1 (clean point, Delta c linearized; row 0 of frame_analysis/apriori is the a-priori one)
        row 2  J^z_k delta_hat + phi_k            exact context forcing, clean state Jacobian
        row 3  J^z_k|c' delta_hat + phi_k        exact context forcing, state Jacobian at z_k under c'
Row 1 leaves O(|delta|^2 + |delta||Delta c| + |Delta c|^2) out, row 2 O(|delta|^2 + |delta||Delta c|), row 3
O(|delta|^2).
"""

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..robustness_bound.transport import ACTION_DIM
from .clouds import chunks


@torch.no_grad()
def clean_trajectory(policy, c, z0):
    """z [N+1, n, chunk, 32] and v [N, n, chunk, 32] on the GPU; c = frame_context(o) at the batch size."""
    zs, vs = [], []
    with sdpa_kernel(SDPBackend.MATH):
        for z, n in chunks(z0, c.batch):
            z, v = policy.sample(c, z)
            zs.append(z[:, :n])
            vs.append(v[:, :n])
    return torch.cat(zs, 1), torch.cat(vs, 1)


@torch.no_grad()
def perturbed_states(policy, c, c_prime, z):
    """z'_k on the FULL 50 x 32 state [N+1, n, chunk, 32], float32 on the CPU.

    perturbed_run truncates every perturbed quantity to the 7 executed action dims, so delta_k = z'_k - z_k on the
    full state is not recoverable from its output. The directional curvature of the paper's eq. 38 needs the full
    state (delta_k is the whole flow state there; the executed selector S enters only through tau and sigma), so
    this runs the perturbed trajectory alone and keeps all 32 channels. It costs N velocity evaluations per batch,
    against the ~4N of perturbed_run, because none of the first-order rows are computed.
    """
    batch = c.batch
    assert z.shape[1] % batch == 0, "number of draws must be a multiple of the batch"
    out = []
    with sdpa_kernel(SDPBackend.MATH):
        for s in range(0, z.shape[1], batch):
            y, run = z[0, s:s + batch], [z[0, s:s + batch]]
            for k in range(policy.N):
                y = policy.step(c_prime, y, k)
                run.append(y)
            out.append(torch.stack(run).cpu())
    return torch.cat(out, 1).numpy()


@torch.no_grad()
def perturbed_run(policy, c, c_prime, z, v):
    """z'_k, v'_k at the clean states and delta_hat_1..3 (real action dims only, float32 on the CPU).

    The number of draws must be a multiple of the contexts' batch, so every batch shares c and c'.
    """
    batch, dt = c.batch, policy.dt
    assert z.shape[1] % batch == 0, "number of draws must be a multiple of the batch"
    dc = c.change(c_prime)
    out = {key: [] for key in ("z_prime", "v_prime", "delta_hat_1", "delta_hat_2", "delta_hat_3")}
    with sdpa_kernel(SDPBackend.MATH):
        for s in range(0, z.shape[1], batch):
            zb, vb = z[:, s:s + batch], v[:, s:s + batch]
            y = zb[0]
            d1 = d2 = d3 = torch.zeros_like(y)
            runs = {"z_prime": [y], "v_prime": [], "delta_hat_1": [d1], "delta_hat_2": [d2], "delta_hat_3": [d3]}
            for k in range(policy.N):
                if k == 0:
                    vp = policy.velocity(c_prime, zb[0], 0)
                    d3 = d2 = dt * (vp - vb[0])
                    y = policy.step(c_prime, y, 0, vp)          # z'_0 = z_0, so v'_0 also moves the perturbed run
                else:
                    vp, jv = policy.velocity_jvp(c_prime, zb[k], d3, k)
                    d3 = d3 + dt * jv + dt * (vp - vb[k])
                    d2 = d2 + dt * policy.velocity_jvp(c, zb[k], d2, k)[1] + dt * (vp - vb[k])
                    y = policy.step(c_prime, y, k)
                d1 = d1 + dt * policy.velocity_jvp(c, zb[k], d1, k, dc)[1]
                for key, x in zip(runs, (y, vp, d1, d2, d3), strict=True):
                    runs[key].append(x)
            for key, xs in runs.items():
                out[key].append(torch.stack(xs)[..., :ACTION_DIM].cpu())
    return {key: torch.cat(xs, 1).numpy() for key, xs in out.items()}
