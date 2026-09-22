"""Second derivatives of the policy along directions: the Hessian responses of the paper's eq. 16, on the velocity
field u_{t_k}(z | c) of the action expert and on the backbone c = VLM(o).

The Euler map is psi_k = z + h u, so its Hessian is h times the velocity's, and the curvature constants of the a
priori bound are operator norms of the velocity's Hessian bilinear maps, ||H[v, w]||_2 <= M ||v||_2 ||w||_2, over
the neighbourhood the perturbed trajectory stays in. Two ways to put a number on them:

(D) directional, at the clean point: M(v, w) = ||H(z_k, c)[v, w]|| for the unit directions the perturbation is known
    to take a priori -- v along row 0's delta_hat_k (frame_analysis/apriori) and w along Delta c-hat = J_VLM Delta o.
    One nested torch.func.jvp each. It is the curvature the Taylor remainder of eq. 35 integrates along the segment,
    taken at the segment's start and in its direction; that it bounds the whole segment is an assumption, checked a
    posteriori with the eq. 56 ratios (flow_deviation.violations). Row 0 and Delta c-hat are linear in Delta o, so
    the (D) constants are the same for every size of one direction.
(U) uniform over directions: sup_{||v|| = 1} ||H[v, v]|| by a higher-order power method, alternating the output
    direction y <- H[v, v] / ||.|| with power iteration on the symmetric matrix A_y = sum_i y_i H_i (its product
    A_y v is the jvp of the vjp). The mixed constant alternates v, w and y. A local maximum, approached from below
    like every power iteration here.

The backbone's constant M_VLM(u) = ||nabla^2 VLM(o)[u, u]|| on the valid prefix tokens is a central difference of
the backbone's jvp (apriori.context_tangent) at o +- eps u over a ladder of eps, with the pair of consecutive eps
that agree best taken as the value (Richardson-extrapolated): forward-over-forward through the 968-token prefix is
the memory risk on one GPU, two jvps are not. The ladder reaches down to eps = 0.01, a decade under the smallest
size the patch directions are drawn at and three under the rays', and every direction measured so far has its
plateau there (yaw 262 for eps <= 0.03, worst patch 3900, brightness 0.058 throughout), so the value is the clean
point's; the ladder is stored so a direction that does not converge can be seen. The backbone is evaluated at
o +- eps u, on the segment only through those probes, never at o' itself, and the perturbed flow is never run.

All norms are l2 of the vectorized objects (the FULL 50 x 32 flow state; the K/V tensors on the valid tokens).
"""

from dataclasses import replace

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .apriori import context_tangent
from .context import layers


def zeros_like_tuple(ts):
    return tuple(torch.zeros_like(t) for t in ts)


def row_norm(x):
    """Per batch row, the l2 norm of a tensor or of a tuple of tensors, float64."""
    if isinstance(x, tuple):
        return torch.sqrt(sum((t.flatten(1).double() ** 2).sum(1) for t in x))
    return x.flatten(1).double().norm(dim=1)


def unit(x):
    """x scaled to unit norm per row (a zero row stays zero)."""
    n = row_norm(x).float().clamp_min(1e-30)
    if isinstance(x, tuple):
        return tuple(t / n.view(-1, *[1] * (t.dim() - 1)) for t in x)
    return x / n.view(-1, *[1] * (x.dim() - 1))


def hessian_response(policy, c, z, k, first, second=None):
    """nabla^2 u_{t_k}(z, c)[first, second], [B, chunk, 32], for tangents first = (dz, dc), second = (dz2, dc2) with
    None for a zero component; `second` defaults to `first`. It is the jvp along `second` of the map
    (c, z) -> J(c, z) first, primals and tangents in the (context, state) order of Policy.velocity_jvp. The
    checkpoint's v is -u, so the sign is flipped."""
    dz, dc = first
    dz = torch.zeros_like(z) if dz is None else dz
    dc = zeros_like_tuple(c.tensors) if dc is None else dc
    dz2, dc2 = (dz, dc) if second is None else second
    dz2 = torch.zeros_like(z) if dz2 is None else dz2
    dc2 = zeros_like_tuple(c.tensors) if dc2 is None else dc2

    def jac(tensors, q):
        return torch.func.jvp(lambda t, x: policy.velocity(c.with_tensors(t), x, k), (tensors, q), (dc, dz))[1]

    with torch.enable_grad():
        return -torch.func.jvp(jac, (c.tensors, z), (dc2, dz2))[1]


@torch.no_grad()
def directional_flow_constants(policy, c, z, dc_hat):
    """(D) per flow step and draw, along row 0's direction v_k = delta_hat_k / ||.|| and w = Delta c-hat / ||.||:

        M_zz = ||H_zz[v_k, v_k]||,    M_zc = ||H_zc[v_k, w]||,    M_cc = ||H_cc[w, w]||     at the clean (z_k, c),

    {"M_zz", "M_zc", "M_cc"} [N, draws] and the full-state ||delta_hat_k|| [N+1, draws] of row 0, recomputed here on
    the full state (the stored row keeps the 7 action dims). At k = 0 row 0 is zero and has no direction: M_zz and
    M_zc are 0 there, where the envelope multiplies them by r_0 = 0 anyway. `dc_hat` is context_tangent's output
    at batch 1; z [N+1, draws, chunk, 32] with draws a multiple of the batch of c."""
    batch, dt = c.batch, policy.dt
    assert z.shape[1] % batch == 0, "number of draws must be a multiple of the batch"
    keep = c.pad[0].bool().view(1, 1, -1, 1)          # the action expert masks the padded prefix tokens: they carry
    w = tuple((t * keep).expand(batch, *t.shape[1:]).contiguous() for t in dc_hat)     # no response and must not
    w_unit = unit(w)                                  # count in the norm the bound multiplies M_zc, M_cc by
    out = {key: [] for key in ("M_zz", "M_zc", "M_cc", "first_order_norm")}
    with sdpa_kernel(SDPBackend.MATH):
        for s in range(0, z.shape[1], batch):
            zb = z[:, s:s + batch]
            d = torch.zeros_like(zb[0])
            norms, zz, zc, cc = [row_norm(d)], [], [], []
            for k in range(policy.N):
                v = unit(d)
                zz.append(row_norm(hessian_response(policy, c, zb[k], k, (v, None))))
                zc.append(row_norm(hessian_response(policy, c, zb[k], k, (v, None), (None, w_unit))))
                cc.append(row_norm(hessian_response(policy, c, zb[k], k, (None, w_unit))))
                d = d + dt * policy.velocity_jvp(c, zb[k], d, k, w)[1]            # row 0 on the full state
                norms.append(row_norm(d))
            for key, xs in (("M_zz", zz), ("M_zc", zc), ("M_cc", cc), ("first_order_norm", norms)):
                out[key].append(torch.stack(xs).cpu())
    return {key: torch.cat(xs, 1).numpy() for key, xs in out.items()}


def valid_norm(c1, tensors):
    """l2 of a context tangent on the valid prefix tokens, the norm Delta c and Delta c-hat are measured in."""
    return float(sum((m.double() ** 2).sum() for pair in layers(c1.with_tensors(tensors)) for m in pair) ** 0.5)


def vlm_curvature(policy, o, u, c1, eps_ladder=(0.01, 0.03, 0.1, 0.3, 1.0, 3.0)):
    """M_VLM(u) for a unit image direction u (one tensor per camera slot of o), by the central difference
    [J_VLM(o + eps u) u - J_VLM(o - eps u) u] / (2 eps) of the backbone's jvp on the eps ladder. The value is the
    Richardson extrapolation of the pair of consecutive eps that agree best (smallest relative gap); the whole
    ladder is returned so the plateau can be inspected, with the largest value on it as a conservative alternative.
    `c1` is the clean context at batch 1 (its valid-token layout sizes the response)."""
    def at(eps):
        slots = list(o.images)
        for slot, du in zip(o.cameras, u, strict=True):
            slots[slot] = o.images[slot] + eps * du
        return context_tangent(policy, replace(o, images=tuple(slots)), u)

    responses, values = {}, {}
    for eps in eps_ladder:
        jp, jm = at(eps), at(-eps)
        responses[eps] = tuple((a - b) / (2 * eps) for a, b in zip(jp, jm, strict=True))
        values[eps] = valid_norm(c1, responses[eps])
    ladder = sorted(eps_ladder)
    gaps = [abs(values[a] - values[b]) / max(values[a], values[b], 1e-30)
            for a, b in zip(ladder[:-1], ladder[1:], strict=True)]
    best = int(np.argmin(gaps))
    small, large = ladder[best], ladder[best + 1]
    rich = tuple((large**2 * fine - small**2 * coarse) / (large**2 - small**2)
                 for fine, coarse in zip(responses[small], responses[large], strict=True))
    return {"M_VLM": valid_norm(c1, rich), "M_VLM_max": max(values.values()), "eps": (small, large),
            "gap": gaps[best], "ladder": {str(e): values[e] for e in ladder}, "response": rich}


@torch.no_grad()
def uniform_flow_constants(policy, c, z, iters=5, inner=4, seed=0):
    """(U) sup_{||v||=1} ||H_zz[v, v]||, sup_{||w||=1} ||H_cc[w, w]|| and sup_{||v||=||w||=1} ||H_zc[v, w]|| per flow
    step and draw at the clean points, by the alternating higher-order power method (from below):
    y <- H[v, v] / ||.||, then `inner` power steps v <- A_y v / ||.|| with A_y v = d/dv (J(z)^T y), the jvp of the
    vjp; the largest ||H[v, v]|| seen is kept. {"M_zz", "M_cc", "M_zc"} [N, draws]."""
    batch = c.batch
    assert z.shape[1] % batch == 0, "number of draws must be a multiple of the batch"
    gen = torch.Generator(device=z.device).manual_seed(seed)
    out = {key: [] for key in ("M_zz", "M_cc", "M_zc")}

    def noise_like(x):
        if isinstance(x, tuple):
            return tuple(torch.randn(t.shape, device=t.device, dtype=t.dtype, generator=gen) for t in x)
        return torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=gen)

    with sdpa_kernel(SDPBackend.MATH):
        for s in range(0, z.shape[1], batch):
            zb = z[:, s:s + batch]
            zz, cc, zc = [], [], []
            for k in range(policy.N):
                zk = zb[k]

                def vjp(y, k=k):
                    """(J^z)^T y, (J^c)^T y of the velocity at (z, c), as a function of (c, z) for a further jvp."""
                    def grad(tensors, q):
                        with torch.enable_grad():
                            gc, gz = torch.func.vjp(lambda t, x: policy.velocity(c.with_tensors(t), x, k), tensors, q)[1](y)
                        return gz, gc
                    return grad

                def hvp(y, dz, dc, k=k, zk=zk):
                    """(A_y dz, A_y dc): the derivative of (J^T y) along (dz, dc), i.e. sum_i y_i H_i [(dz, dc), .]."""
                    dz = torch.zeros_like(zk) if dz is None else dz
                    dc = zeros_like_tuple(c.tensors) if dc is None else dc
                    with torch.enable_grad():
                        _, (gz, gc) = torch.func.jvp(vjp(y), (c.tensors, zk), (dc, dz))
                    return -gz, tuple(-g for g in gc)

                # M_zz
                v, best = unit(noise_like(zk)), torch.zeros(batch, device=zk.device, dtype=torch.float64)
                for _ in range(iters):
                    resp = hessian_response(policy, c, zk, k, (v, None))
                    best = torch.maximum(best, row_norm(resp))
                    y = unit(resp)
                    for _ in range(inner):
                        v = unit(hvp(y, v, None)[0])
                zz.append(best)
                # M_cc
                w, best = unit(noise_like(c.tensors)), torch.zeros(batch, device=zk.device, dtype=torch.float64)
                for _ in range(iters):
                    resp = hessian_response(policy, c, zk, k, (None, w))
                    best = torch.maximum(best, row_norm(resp))
                    y = unit(resp)
                    for _ in range(inner):
                        w = unit(hvp(y, None, w)[1])
                cc.append(best)
                # M_zc: sup over v, w, y of y^T H_zc[v, w]; fix two, move the third
                v, w = unit(noise_like(zk)), unit(noise_like(c.tensors))
                best = torch.zeros(batch, device=zk.device, dtype=torch.float64)
                for _ in range(iters):
                    resp = hessian_response(policy, c, zk, k, (v, None), (None, w))
                    best = torch.maximum(best, row_norm(resp))
                    y = unit(resp)
                    v = unit(hvp(y, None, w)[0])                    # d/dz of (J^c w)^T y
                    w = unit(hvp(y, v, None)[1])                    # d/dc of (J^z v)^T y
                zc.append(best)
            for key, xs in (("M_zz", zz), ("M_cc", cc), ("M_zc", zc)):
                out[key].append(torch.stack(xs).cpu())
    return {key: torch.cat(xs, 1).numpy() for key, xs in out.items()}
