"""The exact three-way split of the one-step residual e_k of the paper's eqs. 67-69.

Around the clean point (z_k, c), with delta_k = z'_k - z_k and the Euler map psi_k(z | c) = z + dt v(z | c),

    e^zz_k = psi_k(z_k + delta_k | c)      - psi_k(z_k | c) - J^z_k delta_k,
    e^cc_k = psi_k(z_k | c + Delta c)      - psi_k(z_k | c) - J^c_k Delta c,
    e^zc_k = psi_k(z_k + delta_k | c + Delta c) - psi_k(z_k + delta_k | c)
             - psi_k(z_k | c + Delta c) + psi_k(z_k | c),

and e_k = e^zz_k + e^cc_k + e^zc_k. Every psi cancels down to a velocity difference, so with z'_k = z_k + delta_k,

    e^zz_k = dt [ v(z'_k | c)  - v(z_k | c)  - dv/dz|_(z_k, c) delta_k ],
    e^cc_k = dt [ v(z_k | c')  - v(z_k | c)  - dv/dc|_(z_k, c) Delta c ],
    e^zc_k = dt [ v(z'_k | c') - v(z'_k | c) - v(z_k | c') + v(z_k | c) ],

whose sum is dt [ v(z'_k | c') - v(z_k | c) - dv/dz delta_k - dv/dc Delta c ] = e_k, the residual of the recursion.

The clean velocity v(z_k | c) is read from a finished run_flow_steps, so each step costs three new evaluations --
v(z_k | c'), v(z'_k | c') and v(z'_k | c) -- plus one jvp for each of the two tangents. Of these only v(z'_k | c),
the perturbed state under the clean context, is absent from every earlier run: it is the evaluation that closes the
system. At k = 0 the shared noise gives delta_0 = 0, so e^zz_0 = e^zc_0 = 0 and e_0 = e^cc_0 exactly.
"""

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..robustness_bound.transport import ACTION_DIM


@torch.no_grad()
def residual_run(policy, c, c_prime, z, v, checks=("state", "context", "cross")):
    """Per step and draw, the three residuals of eqs. 67-69 and the one-step residual e_k they sum to.

    `z` [N+1, draws, chunk, 32] and `v` [N, draws, chunk, 32] are the clean trajectory and its velocities from
    run_flow_steps. `checks` selects which residuals to compute; the perturbed-state evaluations are made only when
    "state" or "cross" is asked for, so dropping both leaves the context term at about a third of the cost. A term
    that was not asked for is returned as zeros, and so is `e_k` unless every term was. Returns the real action dims
    only, float32 on the CPU, each [N, draws, chunk, ACTION_DIM].
    """
    want_state, want_cross, want_context = ("state" in checks, "cross" in checks, "context" in checks)
    perturbed_needed = want_state or want_cross
    full = len(checks) == 3
    want_jz, want_jc = want_state or full, want_context or full
    batch, dt = c.batch, policy.dt
    assert z.shape[1] % batch == 0, "number of draws must be a multiple of the batch"
    dc = c.change(c_prime)
    keys = ("e_zz", "e_cc", "e_zc", "e_k")
    out = {key: [] for key in keys}
    out.update({f"norm_{key}": [] for key in (*keys, "delta")})
    with sdpa_kernel(SDPBackend.MATH):
        for s in range(0, z.shape[1], batch):
            zb, vb = z[:, s:s + batch], v[:, s:s + batch]
            y = zb[0]                                   # z'_0 = z_0 under the shared noise
            runs = {key: [] for key in keys}
            for k in range(policy.N):
                v_c = vb[k]                                                  # v(z_k | c), already measured
                v_cp = policy.velocity(c_prime, zb[k], k)                    # v(z_k | c')
                zero = torch.zeros_like(v_c)
                jz = policy.velocity_jvp(c, zb[k], y - zb[k], k)[1] if want_jz else zero   # dv/dz . delta_k
                jc = policy.velocity_jvp(c, zb[k], zero, k, dc)[1] if want_jc else zero    # dv/dc . Delta c
                e_zz = e_zc = zero
                if k == 0:
                    vp_cp = v_cp                                             # z'_0 = z_0, so both state terms vanish
                else:
                    vp_cp = policy.velocity(c_prime, y, k)                   # v(z'_k | c')
                    if perturbed_needed:
                        vp_c = policy.velocity(c, y, k)                      # v(z'_k | c), the missing evaluation
                        if want_state:
                            e_zz = dt * (vp_c - v_c - jz)
                        if want_cross:
                            e_zc = dt * (vp_cp - vp_c - v_cp + v_c)
                e_cc = dt * (v_cp - v_c - jc) if want_context else zero
                e_k = dt * (vp_cp - v_c - jz - jc) if full else zero
                for key, x in zip(keys, (e_zz, e_cc, e_zc, e_k), strict=True):
                    runs[key].append(x)
                runs.setdefault("delta", []).append(y - zb[k])
                y = y + dt * vp_cp                                           # psi_k(z'_k | c')
            for key, xs in runs.items():
                stacked = torch.stack(xs)
                if key != "delta":
                    out[key].append(stacked[..., :ACTION_DIM].cpu())
                out[f"norm_{key}"].append(stacked.flatten(2).double().norm(dim=2).float().cpu())
    return {key: torch.cat(xs, 1).numpy() for key, xs in out.items()}
