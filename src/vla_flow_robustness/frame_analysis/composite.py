"""The COMPOSITE map G(o) = S z_N(VLM(o)) at fixed flow noise z_0, and its directional curvature along v_o.

Why this module exists
----------------------
Theorem 1 splits the observation perturbation in two at the context:

    Delta o  --VLM-->  Delta c  --flow-->  delta_N  --S-->  the executed chunk,

bounds each stage separately, and pays for the split twice. Eq. 41's second term charges the VLM remainder
e_c the operator norm sigma = ||sum_l S T_{N,l+1} J^c_l||_2 = 0.537 of the WORST context direction, while the
gain of the direction e_c actually points in is ~3e-4 (measured on spatial_t0_step20: a 1400x-4100x loss). Eq.
40's envelope then pays again, with rho_c ~ ||Delta c|| up to 997 inside a quadratic recursion.

The composite map never forms Delta c, so neither price is charged. At a fixed z_0 the whole pipeline is one
smooth map G : observation -> executed chunk, and with v_o = Delta o / ||Delta o|| Taylor's theorem with the
integral remainder gives, per draw,

    G(o + Delta o) - G(o) = J_G(o) Delta o + int_0^1 (1 - s) grad^2 G(o + s Delta o)[Delta o, Delta o] ds,

so, taking (E_{z_0} ||.||^2)^(1/2) and Minkowski,

    W2(P, Q) <= (E ||G(o + Delta o) - G(o)||^2)^(1/2)
             <= (E ||J_G Delta o||^2)^(1/2) + (1/2) M_G(v_o) ||Delta o||^2                 (B_composite)

with the SINGLE directional constant

    M_G(v_o) = (E_{z_0} sup_{s in [0,1]} || grad^2 G(o + s Delta o)[v_o, v_o] ||^2)^(1/2).

The first term is exactly the bound's existing first-order term (row 0 of frame_analysis/apriori: the chain rule
makes J_G Delta o = S d z_N / dc J_VLM Delta o), which tracks the measured W2 to 1-3% over three decades. The
first inequality is the shared-noise coupling, which is the same coupling every measurement in this repo uses.

Measuring M_G along a ray
-------------------------
Every ray perturbs along a FIXED unit image direction u (perturbations/image_direction), so the whole segment
lives on one line and the second directional derivative is a scalar function of arclength. Write

    F(r) = J_G(o + r u) u        [draws, chunk, ACTION_DIM],

the jvp of the composite at the point r along the ray, in the direction of the ray. Then

    d/dr F(r) = grad^2 G(o + r u)[u, u],     G(o + theta u) - G(o) = int_0^theta F(r) dr,

so ONE probe per grid point serves every size, every interpolation point s and both the curvature and the
remainder. `ray_probes` computes F(r) (and G(o + r u) itself) on a grid of r; `curvature_from_probes` turns the
grid into the two constants the bound can use:

    M_G^0      the central difference of F about r = 0, the curvature AT the clean point. A-priori in exactly
               the sense frame_analysis/curvature.vlm_curvature already is (the model is evaluated at o +- eps u,
               never at o'), and it makes B_composite a LEADING-ORDER prediction, valid as ||Delta o|| -> 0.
    M_G^seg    the max of ||dF/dr|| over the grid points inside [0, theta], per draw. This is the sup the
               remainder integral actually needs, estimated on a grid -- the same epistemic status as the
               M_flow the shipped headline B already uses (run_direction_gap maxes eq. 38's constant over a
               five-point s grid on the REALIZED segment and collect_figure_data labels it "NOT a priori at
               this frame"). A coarse grid under-estimates a sup; report it as an estimate, never a certificate.

`remainder_integral` additionally gives the tightest form available from the same probes,

    ||G(o + theta u) - G(o) - theta F(0)|| = ||int_0^theta (F(r) - F(0)) dr|| <= int_0^theta ||F(r) - F(0)|| dr,

which needs no second derivative and no epsilon cancellation at all. It is the reference the two constants are
judged against.

All arrays are indexed [grid point, draw, ...]; norms are l2 of the executed chunk S z_N, the object W2 is
measured on.
"""

from dataclasses import replace

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..robustness_bound.transport import ACTION_DIM
from .apriori import context_tangent
from .clouds import frame_context, image_change


@torch.no_grad()
def composite_jvp(policy, o, u, z0, batch, c=None):
    """(G(o), J_G(o) u) on the executed chunk, both [draws, chunk, ACTION_DIM] float32 on the CPU.

    One pass: `Policy.velocity_jvp` returns the velocity and its tangent together, so the clean trajectory under
    c = VLM(o) and the first-order trajectory along J_VLM u are carried side by side,

        z_{k+1} = z_k + h u_k,      d_{k+1} = d_k + h (J^z_k d_k + J^c_k J_VLM u),      d_0 = 0.

    `u` holds one image tensor per camera slot of o (the ray's unit direction); `z0` is [draws, chunk, 32] on the
    policy's device, `draws` a multiple of `batch`. `c` may be a prebuilt frame_context(policy, o, batch).
    """
    assert z0.shape[0] % batch == 0, "number of draws must be a multiple of the batch"
    c = frame_context(policy, o, batch) if c is None else c
    dc_hat = context_tangent(policy, o, u)                       # J_VLM u, batch 1
    dc = tuple(t.expand(batch, *t.shape[1:]).contiguous() for t in dc_hat)
    dt = policy.dt
    ends, tangents = [], []
    with sdpa_kernel(SDPBackend.MATH):
        for s in range(0, z0.shape[0], batch):
            z = z0[s:s + batch]
            d = torch.zeros_like(z)
            for k in range(policy.N):
                v, dv = policy.velocity_jvp(c, z, d, k, dc)
                z = z + dt * v
                d = d + dt * dv
            ends.append(z[..., :ACTION_DIM].float().cpu())
            tangents.append(d[..., :ACTION_DIM].float().cpu())
    return torch.cat(ends).numpy(), torch.cat(tangents).numpy()


def shifted_observation(o, u, r):
    """clip(o + r u) on the CAMERA slots of o, with `u` one tensor per camera slot.

    perturbations/image_direction.apply_image_direction wants one tensor per IMAGE slot (three, the third a pad)
    while frame_analysis/apriori.context_tangent and frame_analysis/curvature want one per camera slot (two).
    This is the camera-slot form of the same shift, clipped exactly as the measured conditions are, so the grid
    point at r = theta is the observation the condition of size theta feeds the policy.
    """
    slots = list(o.images)
    for slot, du in zip(o.cameras, u, strict=True):
        slots[slot] = (o.images[slot] + r * du).clamp(-1, 1)
    return replace(o, images=tuple(slots))


def ray_probes(policy, o, u, radii, z0, batch, log=None):
    """F(r) and G(o + r u) on a grid of signed arclengths `radii` along the unit direction `u`.

    Returns {"radii", "du_norm", "G", "F"} with G, F of shape [len(radii), draws, chunk, ACTION_DIM] and
    du_norm [len(radii)] the ACHIEVED ||o' - o||: the images are clipped to [-1, 1], so beyond the clip onset
    the grid stops being arclength along u and the ray stops being a straight line. Callers must read du_norm
    and drop the grid points where it has parted from |r|.
    """
    G, F, achieved = [], [], []
    for r in radii:
        o_r = o if r == 0 else shifted_observation(o, u, float(r))
        end, tangent = composite_jvp(policy, o_r, u, z0, batch)
        G.append(end)
        F.append(tangent)
        achieved.append(image_change(o, o_r))
        del o_r                                    # a whole prefix K/V cache per probe: drop it before the next
        torch.cuda.empty_cache()
        if log is not None:
            log(r, achieved[-1], float(np.sqrt(np.mean(np.sum(tangent.reshape(len(tangent), -1) ** 2, axis=1)))))
    return {"radii": np.asarray(radii, dtype=np.float64), "du_norm": np.asarray(achieved, dtype=np.float64),
            "G": np.stack(G), "F": np.stack(F)}


def _flat(x):
    """[grid, draws, ...] -> [grid, draws, features]."""
    x = np.asarray(x, dtype=np.float64)
    return x.reshape(x.shape[0], x.shape[1], -1)


def segment_curvature(probes):
    """||grad^2 G(o + r u)[u, u]|| per draw at the MIDPOINTS of the grid, by the secant slope of F.

    Returns (mid [g-1], slope [g-1, draws]) with mid_j = (r_j + r_{j+1}) / 2 and
    slope_j = ||F(r_{j+1}) - F(r_j)|| / (r_{j+1} - r_j), which is a second-order accurate estimate of
    ||dF/dr|| at mid_j and, over a coarse interval, the mean curvature there rather than its sup.
    """
    r, F = np.asarray(probes["radii"], dtype=np.float64), _flat(probes["F"])
    order = np.argsort(r)
    r, F = r[order], F[order]
    step = np.diff(r)[:, None]
    slope = np.linalg.norm(np.diff(F, axis=0), axis=2) / step
    return (r[:-1] + r[1:]) / 2, slope


def curvature_at_zero(probes, eps=None):
    """M_G^0 per draw [draws]: the central difference ||F(eps) - F(-eps)|| / (2 eps) about the clean point.

    `eps` defaults to the smallest positive grid radius that has a negative twin. Raises if the grid holds no
    symmetric pair, since a one-sided difference is first-order accurate and would report the ladder's own drift
    as curvature.
    """
    r = np.asarray(probes["radii"], dtype=np.float64)
    pairs = sorted(float(x) for x in r if x > 0 and np.any(np.isclose(r, -x)))
    if not pairs:
        raise ValueError("the probe grid holds no symmetric +-eps pair; M_G^0 needs a central difference")
    eps = pairs[0] if eps is None else float(eps)
    F = _flat(probes["F"])
    plus = F[int(np.argmin(np.abs(r - eps)))]
    minus = F[int(np.argmin(np.abs(r + eps)))]
    return np.linalg.norm(plus - minus, axis=1) / (2 * eps), eps


def curvature_ladder(probes):
    """{eps: rms over draws of the central difference at that eps}: the plateau M_G^0 is read off, as
    frame_analysis/curvature.vlm_curvature's ladder is for M_VLM. A ladder that keeps growing toward r = 0 is a
    curvature that is not resolved at the clean point, not a small one."""
    r = np.asarray(probes["radii"], dtype=np.float64)
    out = {}
    for x in sorted(float(v) for v in r if v > 0 and np.any(np.isclose(r, -v))):
        value, _ = curvature_at_zero(probes, x)
        out[x] = float(np.sqrt(np.mean(value**2)))
    return out


def segment_max(probes, theta):
    """M_G^seg(theta) per draw [draws]: max_j ||dF/dr|| over the grid midpoints inside (0, theta].

    The remainder integral only sees the segment [o, o + theta u], so only midpoints inside it may enter. The
    first midpoint is included even when it sits above theta for the very smallest theta, because dropping it
    would leave the max empty and silently report 0 curvature.
    """
    mid, slope = segment_curvature(probes)
    inside = (mid > 0) & (mid <= theta)
    if not inside.any():
        inside = mid == mid[mid > 0].min()
    return slope[inside].max(axis=0)


def remainder_integral(probes, theta, conservative=False):
    """int_0^theta ||F(r) - F(0)|| dr per draw [draws]: the exact bound on the Taylor remainder of G along the
    ray, on the grid points inside [0, theta] (theta itself interpolated linearly).

    This is what (1/2) M_G theta^2 approximates from above; it needs no second derivative, no epsilon
    cancellation and no sup, only F on the segment. It is the tightest form the same probes support and the
    reference the two constants are judged against.

    The integral itself is exact but its QUADRATURE is not. `conservative=False` (the default) uses the trapezoid
    rule, which is the accurate value and can sit a few parts in 10^5 UNDER the true integral where the integrand
    is concave on a coarse interval. `conservative=True` uses the upper rectangle max(y_j, y_{j+1}) dr instead,
    which dominates the integral on every interval where ||F(r) - F(0)|| is monotone -- true along the whole
    segment whenever the curvature does not reverse sign -- at the price of up to 2 g / (1 + g) on an
    interval whose endpoints are in the ratio g, i.e. under 1.5x on a 1-2-5 grid. Report the
    trapezoid as the number and the upper sum when the claim is that the bound holds.
    """
    r, F = np.asarray(probes["radii"], dtype=np.float64), _flat(probes["F"])
    order = np.argsort(r)
    r, F = r[order], F[order]
    zero = int(np.argmin(np.abs(r)))
    if not np.isclose(r[zero], 0.0):
        raise ValueError("the probe grid must hold r = 0")
    keep = (r >= 0) & (r <= theta)
    grid, y = r[keep], np.linalg.norm(F[keep] - F[zero], axis=2)          # [points, draws]
    if grid[-1] < theta:                                                  # linear extrapolation to theta
        above = np.nonzero(r > theta)[0]
        if len(above):
            j, w = above[0], (theta - grid[-1]) / (r[above[0]] - grid[-1])
            y = np.concatenate([y, y[-1:] + w * (np.linalg.norm(F[j] - F[zero], axis=1)[None] - y[-1:])])
            grid = np.concatenate([grid, [theta]])
    if conservative:
        return (np.maximum(y[:-1], y[1:]) * np.diff(grid)[:, None]).sum(axis=0)
    return np.trapezoid(y, grid, axis=0)


def rms(x):
    """(E ||x||^2)^(1/2) over the draw axis of a per-draw scalar or vector."""
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x.reshape(len(x), -1) ** 2 if x.ndim > 1 else x**2)))


def composite_terms(probes, theta):
    """Every size-theta quantity of the composite bound, as rms over draws:

        first_order        (E ||J_G(o) Delta o||^2)^(1/2) = theta rms||F(0)||, the bound's existing first term
        M_G_0, M_G_seg     the two directional curvature constants
        slack_local        (1/2) M_G^0 theta^2        (leading order, a priori at the clean point)
        slack_segment      (1/2) M_G^seg theta^2      (the segment-max form, the bound)
        slack_integral     int_0^theta ||F - F(0)|| dr  (the exact remainder bound, tightest; trapezoid)
        slack_integral_upper  the same integral by the conservative upper rectangle rule
        B_local / B_segment / B_integral / B_integral_upper   first_order + the matching slack
        exact_shift        rms ||G(o + theta u) - G(o)||, the realized paired shift (A POSTERIORI; a check)
    """
    F = _flat(probes["F"])
    r = np.asarray(probes["radii"], dtype=np.float64)
    zero = int(np.argmin(np.abs(r)))
    first = theta * np.linalg.norm(F[zero], axis=1)
    m0 = curvature_at_zero(probes)[0]
    mseg = segment_max(probes, theta)
    integral = remainder_integral(probes, theta)
    out = {"theta": float(theta), "first_order": rms(first), "M_G_0": rms(m0), "M_G_seg": rms(mseg),
           "slack_local": rms(0.5 * m0 * theta**2), "slack_segment": rms(0.5 * mseg * theta**2),
           "slack_integral": rms(integral),
           "slack_integral_upper": rms(remainder_integral(probes, theta, conservative=True))}
    for name in ("local", "segment", "integral", "integral_upper"):
        out[f"B_{name}"] = out["first_order"] + out[f"slack_{name}"]
    at = np.nonzero(np.isclose(r, theta))[0]
    if len(at):
        G = _flat(probes["G"])
        out["exact_shift"] = rms(np.linalg.norm(G[at[0]] - G[zero], axis=1))
    return out
