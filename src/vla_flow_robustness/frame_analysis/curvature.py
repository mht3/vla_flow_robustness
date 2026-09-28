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

from ..robustness_bound.transport import ACTION_DIM, N_EXEC
from .apriori import apriori_states, context_tangent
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


def vlm_curvature(policy, o, u, c1, eps_ladder=(0.01, 0.03, 0.1, 0.3, 1.0, 3.0), third=False):
    """M_VLM(u) for a unit image direction u (one tensor per camera slot of o), by the central difference
    [J_VLM(o + eps u) u - J_VLM(o - eps u) u] / (2 eps) of the backbone's jvp on the eps ladder. The value is the
    Richardson extrapolation of the pair of consecutive eps that agree best (smallest relative gap); the whole
    ladder is returned so the plateau can be inspected, with the largest value on it as a conservative alternative.
    `c1` is the clean context at batch 1 (its valid-token layout sizes the response).

    With `third=True` the SECOND difference of the same jvps is taken as well, which needs the clean jvp J_VLM u
    once more:

        [J_VLM(o + eps u) u + J_VLM(o - eps u) u - 2 J_VLM(o) u] / eps^2 = grad^3 VLM(o)[u, u, u] + O(eps^2),

    reported as "M3_VLM" (its Richardson value) with its own ladder. Note that the CENTRAL difference above is
    even in eps, so its ladder drift measures the FOURTH derivative, not the third: the third derivative needs
    this second difference and is not visible in the M_VLM ladder at all. M3_VLM is the constant eq. 42's
    remainder needs to turn the directional T2 into a bound:

        ||e_c - e_c-hat|| <= (1/6) sup_{t in [0, theta]} ||grad^3 VLM(o + t u)[u, u, u]|| theta^3,

    since e_c = theta^2 int_0^1 (1 - s) g''(s theta) ds and e_c-hat = (theta^2 / 2) g''(0) for g(t) = VLM(o + t u),
    so e_c - e_c-hat = theta^2 int_0^1 (1 - s) [g''(s theta) - g''(0)] ds and int_0^1 (1 - s) s ds = 1/6. The
    value here is the sup's value at t = 0; a segment max needs the same call at shifted base points.
    """
    def at(eps):
        if eps == 0:
            return context_tangent(policy, o, u)
        slots = list(o.images)
        for slot, du in zip(o.cameras, u, strict=True):
            slots[slot] = o.images[slot] + eps * du
        return context_tangent(policy, replace(o, images=tuple(slots)), u)

    responses, values = {}, {}
    thirds, third_values = {}, {}
    clean = at(0.0) if third else None
    for eps in eps_ladder:
        jp, jm = at(eps), at(-eps)
        responses[eps] = tuple((a - b) / (2 * eps) for a, b in zip(jp, jm, strict=True))
        values[eps] = valid_norm(c1, responses[eps])
        if third:
            thirds[eps] = tuple((a + b - 2 * z) / eps**2 for a, b, z in zip(jp, jm, clean, strict=True))
            third_values[eps] = valid_norm(c1, thirds[eps])
    ladder = sorted(eps_ladder)

    def richardson(vals, resp):
        """The pair of consecutive eps that agree best, extrapolated: both differences are O(eps^2) accurate."""
        gaps = [abs(vals[a] - vals[b]) / max(vals[a], vals[b], 1e-30)
                for a, b in zip(ladder[:-1], ladder[1:], strict=True)]
        best = int(np.argmin(gaps))
        small, large = ladder[best], ladder[best + 1]
        rich = tuple((large**2 * fine - small**2 * coarse) / (large**2 - small**2)
                     for fine, coarse in zip(resp[small], resp[large], strict=True))
        return rich, (small, large), gaps[best]

    rich, eps_pair, gap = richardson(values, responses)
    out = {"M_VLM": valid_norm(c1, rich), "M_VLM_max": max(values.values()), "eps": eps_pair,
           "gap": gap, "ladder": {str(e): values[e] for e in ladder}, "response": rich}
    if third:
        rich3, eps3, gap3 = richardson(third_values, thirds)
        out.update(M3_VLM=valid_norm(c1, rich3), M3_VLM_max=max(third_values.values()), M3_eps=eps3,
                   M3_gap=gap3, M3_ladder={str(e): third_values[e] for e in ladder}, M3_response=rich3)
    return out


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


# ---------------------------------------------------------------------------------------------------------------
# Paper draft 15: ONE joint directional constant (eq. 38) in place of the three per-block constants above.
#
#   x_k = [z_k; c],   Delta x_k = [delta_k; Delta c],   v_k = Delta x_k / ||Delta x_k||_2,
#   M_{k,v_k} = sup_{s in [0,1]} || grad^2 u_{t_k}(x_k + s Delta x_k)[v_k, v_k] ||_2.
#
# ||Delta x_k||^2 = ||delta_k||^2 + ||Delta c||^2 (eq. 48) holds by concatenation, so there is no cross term in the
# norm; the state-state, context-context and mixed curvature all live INSIDE the single response above. The whole
# 50 x 32 flow state is delta_k here -- the executed selector S enters the bound only through tau and sigma.
# ---------------------------------------------------------------------------------------------------------------


def masked_context(c, dc):
    """`dc` with the padded prefix tokens zeroed, broadcast to c's batch.

    The action expert masks the padded tokens, so they carry no response; leaving them in would put norm budget in
    coordinates the flow never reads and shrink the state block's share of the joint direction.
    """
    keep = c.pad[0].bool().view(1, 1, -1, 1)
    return tuple((t * keep).expand(c.batch, *t.shape[1:]).contiguous() for t in dc)


def shifted_context(c, dc, s):
    """c + s * dc in c's layout (s = 0 returns c itself)."""
    if s == 0:
        return c
    return c.with_tensors(tuple(t + s * d for t, d in zip(c.tensors, dc, strict=True)))


S_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
# The interpolation grid of eq. 60/65. Cost is linear in |S| and one probe is ~250 ms (a forward-over-forward
# through the whole action expert, batch-insensitive: 214 ms at batch 4, 249 ms at batch 16), so the total is
#     conditions x flow steps x (draws / batch) x |S| x 250 ms.
# A denser grid is a tighter max; five points keeps a frame's sweep under ten minutes. Pass s_grid to change it.


@torch.no_grad()
def joint_flow_curvature(policy, c, z, delta, dc, s_grid=S_GRID):
    """M_{k,v_k} of eq. 38, [N, draws]: the directional constant along the REALIZED joint perturbation.

    The DIRECTION v_k is fixed -- it is the direction of interest, which is the whole point of this rung. The max
    is a grid search over s alone: WHERE along the segment x_k + s Delta x_k the curvature is largest. `c` is the
    base context and `dc` shifts it, so at interpolation point s the response is taken at state z_k + s delta_k
    AND context c + s Delta c, not at the clean point. A coarse grid under-estimates the sup; the default S_GRID is
    five points, which keeps a frame's sweep under ten minutes, and cost is linear in |s_grid|. `delta` is the realized z'_k - z_k on the
    full 50 x 32 state ([N+1, draws, chunk, 32]; run_flow_steps --full-state), `dc` the context displacement in
    Context.tensors layout at batch 1 or at c's batch.

    This uses the realized perturbed trajectory, so it is an a-posteriori quantity: it is the tightest rung of the
    ladder (the curvature in exactly the direction the perturbation takes), not an a priori certificate.
    """
    batch = c.batch
    assert z.shape[1] % batch == 0, "number of draws must be a multiple of the batch"
    w = masked_context(c, dc)
    dc_norm = row_norm(w)[:1]                                   # ||Delta c||, one value: dc does not vary by draw
    out = []
    with sdpa_kernel(SDPBackend.MATH):
        for start in range(0, z.shape[1], batch):
            zb, db = z[:, start:start + batch], delta[:, start:start + batch]
            steps = []
            for k in range(policy.N):
                dz = db[k]
                scale = torch.sqrt(row_norm(dz) ** 2 + dc_norm**2).float().clamp_min(1e-30)   # ||Delta x_k||
                v_z = dz / scale.view(-1, *[1] * (dz.dim() - 1))
                v_c = tuple(t / scale.view(-1, *[1] * (t.dim() - 1)) for t in w)
                best = torch.zeros(batch, device=zb.device, dtype=torch.float64)
                for s in s_grid:
                    cs = shifted_context(c, w, s)          # a full K/V cache: build one per s, never all of them
                    resp = hessian_response(policy, cs, zb[k] + s * dz, k, (v_z, v_c))
                    best = torch.maximum(best, row_norm(resp))
                    del cs, resp
                steps.append(best)
            out.append(torch.stack(steps).cpu())
    return torch.cat(out, 1).numpy()


@torch.no_grad()
def ball_flow_curvature(policy, c, z, iters=8, inner=4, seed=0):
    """M_k^ball, [N, draws]: sup over ALL unit joint directions v = (v_z, v_c) of ||grad^2 u_{t_k}[v, v]||.

    The largest singular value of the joint Hessian bilinear map -- the worst case, which ignores which direction
    the perturbation actually takes. Alternating higher-order power method: y <- H[v, v] / ||.||, then `inner`
    power steps v <- A_y v / ||.|| with A_y v the jvp of the vjp, keeping the largest ||H[v, v]|| seen.

    Two things this does that the old per-block uniform_flow_constants did not, both load-bearing here:

    * it RESTARTS from a state-dominated and a context-dominated initialisation and keeps the larger value. The
      context block (~968 tokens x layers x 2) dwarfs the 1600-entry state block, so a random joint start puts
      essentially all the unit norm in the context and converges to sup ||H_cc[w, w]||, never seeing the state;
    * it MASKS the padded prefix tokens, as the directional constant does.

    This is a power method approached FROM BELOW with no convergence criterion, so it under-estimates the sup: it
    is a lower estimate of the worst case at `iters` iterations, not a certified maximum. Report it as such.
    """
    batch = c.batch
    assert z.shape[1] % batch == 0, "number of draws must be a multiple of the batch"
    gen = torch.Generator(device=z.device).manual_seed(seed)
    keep = c.pad[0].bool().view(1, 1, -1, 1)

    def noise_state(zk):
        return torch.randn(zk.shape, device=zk.device, dtype=zk.dtype, generator=gen)

    def noise_context():
        return tuple((torch.randn(t.shape, device=t.device, dtype=t.dtype, generator=gen) * keep).expand(
            batch, *t.shape[1:]).contiguous() for t in c.tensors)

    def joint_unit(v_z, v_c):
        """(v_z, v_c) scaled so ||[v_z; v_c]||_2 = 1 per row."""
        n = torch.sqrt(row_norm(v_z) ** 2 + row_norm(v_c) ** 2).float().clamp_min(1e-30)
        shape = lambda t: n.view(-1, *[1] * (t.dim() - 1))       # noqa: E731
        return v_z / shape(v_z), tuple(t / shape(t) for t in v_c)

    out = []
    with sdpa_kernel(SDPBackend.MATH):
        for start in range(0, z.shape[1], batch):
            zb = z[:, start:start + batch]
            steps = []
            for k in range(policy.N):
                zk = zb[k]

                def vjp(y, k=k, zk=zk):
                    def grad(tensors, q):
                        with torch.enable_grad():
                            gc, gz = torch.func.vjp(
                                lambda tt, x: policy.velocity(c.with_tensors(tt), x, k), tensors, q)[1](y)
                        return gz, gc
                    return grad

                def hvp(y, dz, dc, k=k, zk=zk):
                    with torch.enable_grad():
                        _, (gz, gc) = torch.func.jvp(vjp(y), (c.tensors, zk), (dc, dz))
                    return -gz, tuple(-g * keep for g in gc)

                best = torch.zeros(batch, device=zk.device, dtype=torch.float64)
                for state_dominated in (True, False):            # both restarts: see the docstring
                    v_z = noise_state(zk) * (1.0 if state_dominated else 1e-3)
                    v_c = tuple(t * (1e-3 if state_dominated else 1.0) for t in noise_context())
                    v_z, v_c = joint_unit(v_z, v_c)
                    for _ in range(iters):
                        resp = hessian_response(policy, c, zk, k, (v_z, v_c))
                        best = torch.maximum(best, row_norm(resp))
                        y = unit(resp)
                        del resp
                        for _ in range(inner):
                            gz, gc = hvp(y, v_z, v_c)
                            v_z, v_c = joint_unit(gz, gc)
                            del gz, gc
                        del y
                steps.append(best)
            torch.cuda.empty_cache()           # forward-over-reverse through the prefix peaks hard
            out.append(torch.stack(steps).cpu())
    return torch.cat(out, 1).numpy()


# ---------------------------------------------------------------------------------------------------------------
# The worst case over the flow-state deviation alone, with the context change KNOWN. The residual of one Euler step
# is bounded by grad^2 u[x, x] at x = [delta_k; Delta c], and by blocks
#
#   ||grad^2 u[x, x]|| <= ||H_cc[Delta c, Delta c]|| + 2 ||delta_k|| ||H_zc[., Delta c]||_op + ||delta_k||^2 ||H_zz||_op,
#
# directional in the known Delta c and worst case over delta_k through the two operator norms. The ball constant
# above is instead worst case over the context direction too. Exactly (a context stage at z_k, then a state stage at
# c' = c + Delta c), the constants are A = sup_s ||H_cc(z_k, c + s Delta c)[Delta c, Delta c]||, B = ||Delta c|| times
# sup_s ||H_zc(z_k, c + s Delta c)[., Delta c-hat]||_op and C = sup ||H_zz||_op over the states within r_k of z_k at c';
# state_block_curvature and mixed_block_norm evaluate theirs at the point they are given (run_context_worst_delta: the
# clean point), by power iteration from below.
# ---------------------------------------------------------------------------------------------------------------


def joint_hvp(policy, c, zk, k, y, dz, dc):
    """(H^y [dz; dc]) split into its (state, context) parts, for the Hessian H^y = grad^2 <y, u_{t_k}> of the scalar
    <y, u> at the clean point (zk, c): a jvp along (dc, dz) of the vjp of the velocity at y, the ball's product.
    Padded prefix tokens are masked; the checkpoint's v is -u, so the sign is flipped."""
    keep = c.pad[0].bool().view(1, 1, -1, 1)

    def grad(tensors, q):
        with torch.enable_grad():
            gc, gz = torch.func.vjp(lambda tt, x: policy.velocity(c.with_tensors(tt), x, k), tensors, q)[1](y)
        return gz, gc

    with torch.enable_grad():
        _, (gz, gc) = torch.func.jvp(grad, (c.tensors, zk), (dc, dz))
    return -gz, tuple(-g * keep for g in gc)


@torch.no_grad()
def state_block_curvature(policy, c, z, iters=5, inner=4, seed=0):
    """||H_zz||_op per flow step and draw, [N, draws]: sup over unit STATE directions v_z of ||grad^2 u[v_z, v_z]||
    at the clean states, by the ball's alternating power method with the context block held at zero. A power
    method from below, like the ball: a lower estimate of the sup."""
    batch = c.batch
    assert z.shape[1] % batch == 0, "number of draws must be a multiple of the batch"
    gen = torch.Generator(device=z.device).manual_seed(seed)
    zero_c = zeros_like_tuple(c.tensors)
    out = []
    with sdpa_kernel(SDPBackend.MATH):
        for start in range(0, z.shape[1], batch):
            zb = z[:, start:start + batch]
            steps = []
            for k in range(policy.N):
                zk = zb[k]
                v_z = unit(torch.randn(zk.shape, device=zk.device, dtype=zk.dtype, generator=gen))
                best = torch.zeros(batch, device=zk.device, dtype=torch.float64)
                for _ in range(iters):
                    resp = hessian_response(policy, c, zk, k, (v_z, None))
                    best = torch.maximum(best, row_norm(resp))
                    y = unit(resp)
                    for _ in range(inner):
                        v_z = unit(joint_hvp(policy, c, zk, k, y, v_z, zero_c)[0])
                    del resp, y
                steps.append(best)
            torch.cuda.empty_cache()
            out.append(torch.stack(steps).cpu())
    return torch.cat(out, 1).numpy()


@torch.no_grad()
def mixed_block_norm(policy, c, z, dc, iters=8, seed=0):
    """||H_zc[., Delta c-hat]||_op per flow step and draw, [N, draws], at the clean states: the largest singular value
    of the linear map L delta = grad^2 u[(delta, 0), (0, Delta c-hat)] on the flow state, Delta c-hat = Delta c /
    ||Delta c|| (masked), by power iteration on L^T L. L^T y is the state part of H^y [0; Delta c-hat]. From below."""
    batch = c.batch
    assert z.shape[1] % batch == 0, "number of draws must be a multiple of the batch"
    gen = torch.Generator(device=z.device).manual_seed(seed)
    w = masked_context(c, dc)
    w = tuple(t / row_norm(w).float().clamp_min(1e-30).view(-1, *[1] * (t.dim() - 1)) for t in w)
    out = []
    with sdpa_kernel(SDPBackend.MATH):
        for start in range(0, z.shape[1], batch):
            zb = z[:, start:start + batch]
            steps = []
            for k in range(policy.N):
                zk = zb[k]
                d = unit(torch.randn(zk.shape, device=zk.device, dtype=zk.dtype, generator=gen))
                best = torch.zeros(batch, device=zk.device, dtype=torch.float64)
                for _ in range(iters):
                    ld = hessian_response(policy, c, zk, k, (d, None), (None, w))
                    best = torch.maximum(best, row_norm(ld))
                    d = unit(joint_hvp(policy, c, zk, k, ld, torch.zeros_like(zk), w)[0])     # L^T L d
                    del ld
                steps.append(best)
            torch.cuda.empty_cache()
            out.append(torch.stack(steps).cpu())
    return torch.cat(out, 1).numpy()


# ---------------------------------------------------------------------------------------------------------------
# The tube constant of Theorem 1 (draft 21, eqs. 35-41). With the context change known, the one-step residual is
#
#   e_k = h int_0^1 (1 - s) grad^2 u(x_k + s w)[w, w] ds,   w = (delta_k, Delta c),  x_k = (z_k, c),
#
# and delta_k is unknown only up to the tube ||delta_k - delta-hat_k||_F <= r_k around the first-order prediction, so
#
#   M-bar_k = sup_{s in [0, 1], ||d - delta-hat_k||_F <= r_k} ||grad^2 u(x_k + s w)[w, w]||_F,   w = (d, Delta c),
#   r_0 = 0,  r_{k+1} = ||J^z_k||_op r_k + (h/2) M-bar_k,
#
# the magnitude of w included. The radius at step k depends on the constants before it, so the steps are sequential.
# ---------------------------------------------------------------------------------------------------------------


def tube_response(policy, c, zk, k, d, w, s):
    """grad^2 u(z_k + s d, c + s Delta c)[(d, Delta c), (d, Delta c)], [B, chunk, 32]; `w` the masked Delta c at c's
    batch."""
    return hessian_response(policy, shifted_context(c, w, s), zk + s * d, k, (d, w))


def tube_flow_curvature(policy, c, ch, z, states, dc, a, h, s_grid=S_GRID, steps=2, moving_point=False, eps=0.05,
                        refine_interior=False, starts=0, seed=0):
    """M-bar_k and the radii of the tube recursion, per flow step and draw.

    For each step k in order:

    1. the centre value (d = delta-hat_k) at every s of `s_grid`, and with `refine_interior`, where a draw's centre
       peaks at an interior s, also at that s +- half a grid step (interior peaks occur at ||Delta c||_F >~ 350);
    2. where r_k > 0, an ascent over e = d - delta-hat_k in the Frobenius ball ||e|| <= r_k at s = 0, s = 1 and every
       s some draw's centre peaks at. Each step takes the response F = grad^2 u(x)[w, w] at the current point
       x = x_k + s w, its unit direction y, and the gradient of <y, F> in d: 2 (H^y w)_z with the evaluation point held
       fixed (one forward-over-reverse product, joint_hvp), plus with `moving_point` the point's own motion
       s (d/dtau)(H^y(x_k + tau w) w)_z by a backward difference at s - eps (a second product); then e = r_k unit(that)
       -- the exact maximiser of the linearised objective over the ball -- and the exact ||F|| there. The first step
       also evaluates -e and continues from the better of the two.
    3. with `starts` > 0, at each of those s, that many more chains of `steps` ascent steps, from the two radial points
       delta-hat_k (1 +- r_k / ||delta-hat_k||) of the tube's boundary and then from random points of it (seeded by
       `seed`): for a tube much wider than its centre, where one chain from the centre can miss the maximum.

    Every value kept is the exact ||F|| at an admissible (s, d), the moving point included; M-bar_k is the largest: a
    max over admissible points, a lower estimate of the tube's sup, and at r_k = 0 the predicted segment's value
    exactly. (Reverse mode through the double jvp, for the full gradient, does not fit a 32 GB card.)

    Evaluations run at c's batch (16), the Hessian-vector products at ch's (4, forward-over-reverse is the memory
    peak). `states` [N+1, draws, chunk, 32] is delta-hat (apriori.apriori_states, on the GPU); `a` [N, draws] is
    ||J^z_k||_op. Returns {"M_bar" [N, draws], "r" [N+1, draws], "M_pred" [N, draws] (the centre value, max over
    s_grid), "profile" [S, N, draws] (the best value at each s of s_grid), "gain" [N, draws] = M_bar / M_pred,
    "winner" [N, draws] (0 the centre, 1 the first step, 2 its antipode, 3 a later step, 4 an extra start's chain),
    "s_best" [N, draws]}."""
    B, b = c.batch, ch.batch
    assert z.shape[1] % B == 0 and B % b == 0, "draws must be a multiple of c's batch, and c's batch of ch's"
    w, wh = masked_context(c, dc), masked_context(ch, dc)
    a = torch.as_tensor(np.asarray(a), dtype=torch.float64)
    half = (s_grid[1] - s_grid[0]) / 2
    out = {key: [] for key in ("M_bar", "r", "M_pred", "profile", "winner", "s_best")}
    gen = torch.Generator(device=z.device).manual_seed(seed)

    def direction(zk, k, d, y, s):
        """The ascent direction at (s, d) for the response direction y, [B, chunk, 32], in chunks of ch's batch."""
        chs = shifted_context(ch, wh, s)
        g = torch.cat([joint_hvp(policy, chs, zk[j:j + b] + s * d[j:j + b], k, y[j:j + b], d[j:j + b], wh)[0]
                       for j in range(0, B, b)])
        if moving_point and s > 0:
            chm = shifted_context(ch, wh, s - eps)
            gm = torch.cat([joint_hvp(policy, chm, zk[j:j + b] + (s - eps) * d[j:j + b], k, y[j:j + b], d[j:j + b],
                                      wh)[0] for j in range(0, B, b)])
            g = 2 * g + s * (g - gm) / eps
            del chm, gm
        return g

    with sdpa_kernel(SDPBackend.MATH):
        for start in range(0, z.shape[1], B):
            zb, db = z[:, start:start + B], states[:, start:start + B]
            r = torch.zeros(B, dtype=torch.float64, device=z.device)
            store = {key: [] for key in out}
            store["r"].append(r.clone())
            for k in range(policy.N):
                zk, dk = zb[k], db[k]
                val, resp = {}, {}
                with torch.no_grad():
                    for s in s_grid:
                        resp[s] = tube_response(policy, c, zk, k, dk, w, s)
                        val[s] = row_norm(resp[s])
                    grid = torch.stack([val[s] for s in s_grid])
                    peaks = {s_grid[i] for i in grid.argmax(0).tolist()}
                    for s0 in sorted(p for p in peaks if 0 < p < 1) if refine_interior else ():   # off: the grid
                        for s in (s0 - half, s0 + half):
                            if s not in val:
                                resp[s] = tube_response(policy, c, zk, k, dk, w, s)
                                val[s] = row_norm(resp[s])
                code_of = {s: torch.zeros(B, dtype=torch.int8, device=z.device) for s in val}   # 0: the centre
                pred_k = grid.max(0).values
                ss = sorted(val)
                best_s = torch.tensor(ss, device=z.device)[torch.stack([val[s] for s in ss]).argmax(0)]
                if float(r.max()) > 0:
                    rr = r.float().view(-1, *[1] * (dk.dim() - 1))
                    ascend = sorted({0.0, 1.0} | {float(v) for v in best_s.tolist()})
                    for s in ascend:
                        e, F = torch.zeros_like(dk), resp[s]
                        for i in range(steps):
                            g = direction(zk, k, dk + e, unit(F), s)
                            e = rr * unit(g)                                  # the linearisation's maximiser
                            del g
                            with torch.no_grad():
                                F = tube_response(policy, c, zk, k, dk + e, w, s)
                                v = row_norm(F)
                                code = torch.full((B,), 1 if i == 0 else 3, dtype=torch.int8, device=z.device)
                                if i == 0:                                   # the opposite side; go on from the better
                                    Fm = tube_response(policy, c, zk, k, dk - e, w, s)
                                    vm = row_norm(Fm)
                                    flip = vm > v
                                    e = torch.where(flip.view(-1, *[1] * (dk.dim() - 1)), -e, e)
                                    F = torch.where(flip.view(-1, *[1] * (F.dim() - 1)), Fm, F)
                                    code = torch.where(flip, torch.full_like(code, 2), code)
                                    v = torch.maximum(v, vm)
                                    del Fm
                                up = v > val[s]
                                val[s] = torch.where(up, v, val[s])
                                code_of[s] = torch.where(up, code, code_of[s])
                        for j in range(starts):          # more chains: the two radial boundary points, then random
                            e = rr * unit(dk if j < 2 else torch.randn(dk.shape, generator=gen, device=dk.device,
                                                                        dtype=dk.dtype)) * (-1.0 if j == 1 else 1.0)
                            for i in range(steps + 1):
                                if i:
                                    g = direction(zk, k, dk + e, unit(F), s)
                                    e = rr * unit(g)
                                    del g
                                with torch.no_grad():
                                    F = tube_response(policy, c, zk, k, dk + e, w, s)
                                    v = row_norm(F)
                                    up = v > val[s]
                                    val[s] = torch.where(up, v, val[s])
                                    code_of[s] = torch.where(up, torch.full_like(code_of[s], 4), code_of[s])
                    del resp
                ss = sorted(val)
                allv = torch.stack([val[s] for s in ss])
                best_k = allv.max(0).values
                at = allv.argmax(0)
                best_s = torch.tensor(ss, device=z.device, dtype=torch.float64)[at]
                winner = torch.stack([code_of[s] for s in ss]).gather(0, at.view(1, -1))[0]
                store["M_bar"].append(best_k)
                store["M_pred"].append(pred_k)
                store["profile"].append(torch.stack([val[s] for s in s_grid]))
                store["winner"].append(winner)
                store["s_best"].append(best_s)
                r = a[k, start:start + B].to(r.device) * r + h / 2 * best_k            # eq. 40
                store["r"].append(r.clone())
                torch.cuda.empty_cache()
            for key in out:
                out[key].append(torch.stack(store[key], 1 if key == "profile" else 0).cpu())
    res = {key: torch.cat(v, -1).numpy() for key, v in out.items()}
    res["gain"] = res["M_bar"] / np.maximum(res["M_pred"], 1e-300)
    return res



@torch.no_grad()
def fixed_tube_curvature(policy, c, z, states, dc, a, h, s_grid=S_GRID, random_dirs=0, seed=0, realized=None):
    """M-bar_k and the radii of the tube recursion by a FIXED GRID SEARCH, per flow step and draw: the exact
    ||grad^2 u(x_k + s w)[w, w]||_F, w = (d, Delta c), at every s of `s_grid` and every d of one fixed candidate set,
    and the largest. The same set, so the same cost, at every point:

        the centre           d = delta-hat_k
        the radial pair      d = delta-hat_k (1 +- r_k / ||delta-hat_k||)       (the tube's boundary along its centre)
        `random_dirs` more   d = delta-hat_k + r_k u_j, u_j fixed unit directions of the flow state drawn once from
                             `seed` (the same at every step, draw and point)
    At k = 0, r_0 = 0 and every candidate is the centre, which alone is evaluated. Every value is at an admissible
    point, so M-bar_k is a max over admissible points, a lower estimate of the sup. Steps run in order (r_k sets step
    k's candidates): r_0 = 0, r_{k+1} = ||J^z_k|| r_k + (h/2) M-bar_k (eq. 40). Nothing here reads the perturbed flow,
    except as a CHECK: with `realized` (the measured delta_k = z'_k - z_k, [N+1, draws, chunk, 32]) its value on the
    same s grid is evaluated in the same calls and returned as "M_real", and it enters neither M-bar_k nor the radii
    (so later candidates stay a priori).

    `c` is the clean context at a batch of rows that is a multiple of the draws: candidates are evaluated
    rows / draws at a time, stacked on the batch axis (one call costs the same at 8 rows as at 16). `z`, `states`
    [N+1, draws, chunk, 32] are the clean trajectory and delta-hat on the GPU; `a` [N, draws] is ||J^z_k||_op.
    Returns {"M_bar", "M_pred" (the centre's), "M_real" (with `realized`), "winner" (candidate index: 0 centre, 1 and
    2 the radial pair, 3.. the random ones), "s_best" [N, draws],
    "profile" [S, N, draws] (the best candidate at each s), "r" [N+1, draws], "gain" = M_bar / M_pred}."""
    draws = z.shape[1]
    rows = c.batch
    assert rows % draws == 0, "the context's batch must be a multiple of the draws"
    group = rows // draws
    w = masked_context(c, dc)
    a = torch.as_tensor(np.asarray(a), dtype=torch.float64).to(z.device)
    gen = torch.Generator(device=z.device).manual_seed(seed)
    fixed = [unit(torch.randn(z.shape[2:], generator=gen, device=z.device, dtype=z.dtype)[None])[0]
             for _ in range(random_dirs)]                                   # [chunk, 32] each, unit Frobenius norm
    r = torch.zeros(draws, dtype=torch.float64, device=z.device)
    keys = ("M_bar", "M_pred", "winner", "s_best", "profile") + (("M_real",) if realized is not None else ())
    store = {key: [] for key in keys}
    radii = [r.clone()]
    with sdpa_kernel(SDPBackend.MATH):
        for k in range(policy.N):
            zk, dk = z[k], states[k]
            rr = r.float().view(-1, *[1] * (dk.dim() - 1))
            cands = [dk]
            if float(r.max()) > 0:
                cands += [dk + rr * unit(dk), dk - rr * unit(dk)] + [dk + rr * u for u in fixed]
            if realized is not None:
                cands.append(realized[k])
            vals = torch.zeros(len(cands), len(s_grid), draws, dtype=torch.float64, device=z.device)
            for g0 in range(0, len(cands), group):
                part = cands[g0:g0 + group]
                pad = group - len(part)                                    # fill the rows with the centre
                d_rows = torch.cat(part + [dk] * pad)
                z_rows = zk.repeat(group, *[1] * (zk.dim() - 1))
                for i, s in enumerate(s_grid):
                    v = row_norm(tube_response(policy, c, z_rows, k, d_rows, w, s)).view(group, draws)
                    vals[g0:g0 + len(part), i] = v[:len(part)]
            n_prior = len(cands) - (1 if realized is not None else 0)       # the a-priori candidates
            best_over_s = vals[:n_prior].max(1).values                      # [candidates, draws]
            m_bar, winner = best_over_s.max(0)
            store["M_bar"].append(m_bar)
            store["M_pred"].append(best_over_s[0])
            store["winner"].append(winner)
            store["s_best"].append(torch.tensor(s_grid, device=z.device, dtype=torch.float64)[
                vals[winner, :, torch.arange(draws, device=z.device)].argmax(1)])    # [draws, S] -> the best s
            store["profile"].append(vals[:n_prior].max(0).values)          # [S, draws]
            if realized is not None:
                store["M_real"].append(vals[-1].max(0).values)
            r = a[k] * r + h / 2 * m_bar                                    # eq. 40
            radii.append(r.clone())
            torch.cuda.empty_cache()
    res = {key: torch.stack(v, 1 if key == "profile" else 0).cpu().numpy() for key, v in store.items()}
    res["r"] = torch.stack(radii).cpu().numpy()
    res["gain"] = res["M_bar"] / np.maximum(res["M_pred"], 1e-300)
    return res

# ---------------------------------------------------------------------------------------------------------------
# The backbone remainder carried through the sampler WITH its direction (T2 of eq. 41 and the drive of eq. 40).
#
# Eq. 41 multiplies the size of the backbone curvature, (1/2) M^VLM ||Delta o||^2, by sigma, the gain of the WORST
# context direction, and eq. 40 does the same per step with ||J^c_k||. The remainder is a vector whose direction is
# known, and eq. 42 writes it exactly as
#
#   e_c = ||Delta o||^2 int_0^1 (1 - s) grad^2 VLM(o + s Delta o)[v_o, v_o] ds,
#
# so for the linear clean chain L_k = sum_{l<k} T_{k,l+1} J^c_l (the map that turns Delta c-hat into row 0)
#
#   ||L_k e_c|| <= (1/2) ||Delta o||^2 sup_s ||L_k grad^2 VLM(o + s Delta o)[v_o, v_o]||,
#
# which takes the same sup along the segment as eq. 36 and no operator norm at all.
# ---------------------------------------------------------------------------------------------------------------


def propagated_vlm_curvature(policy, o, tangent, c, c1, z, s_grid=S_GRID,
                             eps_ladder=(0.01, 0.03, 0.1, 0.3, 1.0, 3.0)):
    """The backbone's second-order response along Delta o, pushed through the clean first-order chain, at each
    point s of the segment o + s Delta o.

    `tangent` is Delta o = o' - o, one tensor per camera slot of o (apriori.image_tangent), and the direction is
    v_o = Delta o / ||Delta o||, so a ray the clip bends keeps the direction it actually takes. At each s the
    response H(s) = grad^2 VLM(o + s Delta o)[v_o, v_o] is vlm_curvature's central difference at the shifted base
    point, and apriori_states carries it through the same recursion as row 0, on the full 50 x 32 state:

        m[s, k] = ||L_k H(s)||_2,        L_k = sum_{l<k} T_{k,l+1} J^c_l  along the clean flow states z.

    Returns {"s": [S], "M_VLM": [S] (||H(s)|| on the valid tokens, Richardson), "M_VLM_max" [S], "eps" [S, 2] and
    "gap" [S] (vlm_curvature's ladder diagnostics, so a point of the segment that does not converge can be seen),
    "full": [S, N+1, draws], "executed": [S, N+1, draws] (the same norm on the executed chunk S z_k)}, float64,
    all at the UNIT direction: at this condition the terms of the bound are (1/2) ||Delta o||^2 times their max
    over s. `c` is the clean context at the batch of z's chunks and `c1` at batch 1 (vlm_curvature sizes its norm
    by it).

    s = 0 needs the clean o alone. Every s > 0 evaluates the BACKBONE on the segment (s = 1 is o' itself, +- eps),
    which is what the sup of eq. 36 asks for; the sampler is never run at a perturbed context.
    """
    theta = float(torch.sqrt(sum((t.double() ** 2).sum() for t in tangent)))
    if theta == 0:
        raise ValueError("Delta o = 0 has no direction")
    v = tuple(t / theta for t in tangent)
    out = {"M_VLM": [], "M_VLM_max": [], "eps": [], "gap": [], "full": [], "executed": []}
    for s in s_grid:
        slots = list(o.images)
        for slot, du in zip(o.cameras, tangent, strict=True):
            slots[slot] = o.images[slot] + s * du
        vlm = vlm_curvature(policy, replace(o, images=tuple(slots)), v, c1, eps_ladder)
        states = apriori_states(policy, c, vlm["response"], z)                # [N+1, draws, chunk, 32]
        for key in ("M_VLM", "M_VLM_max", "eps", "gap"):
            out[key].append(vlm[key])
        out["full"].append(states.flatten(2).double().norm(dim=2).cpu().numpy())
        out["executed"].append(states[..., :N_EXEC, :ACTION_DIM].flatten(2).double().norm(dim=2).cpu().numpy())
        del states, vlm
    return {"s": np.asarray(s_grid, dtype=np.float64), **{k: np.asarray(x, dtype=np.float64) for k, x in out.items()}}
