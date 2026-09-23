"""How much of a context direction lies in the range of the input-to-context Jacobian.

The isotropy experiment perturbs the context directly, and the objection to it is that `c + w` may be a context no
camera can produce. That is a question about one linear map. With c = f(o) and J = J_f(o) = df/do at the clean
observation, the local reachable set is exactly range(J), and the share of a target that lies in it is

    explained(Delta c) = 1 - min_{Delta o} ||J Delta o - Delta c||_2^2 / ||Delta c||_2^2 = cos^2(P_range Delta c, Delta c),

a convex least-squares problem with a definite answer -- unlike a gradient descent on the nonlinear f(o + Delta o),
which can only ever report the best point it happened to reach.

J is never materialised: it is 301,056 inputs by 5.3 million outputs. `J v` is one forward-mode jvp through the
backbone and `J^T w` one reverse-mode vjp, and CGNR (conjugate gradients on the normal equations J^T J x = J^T b)
needs one of each per iteration. CGNR decreases ||J x - b|| monotonically, so the trace is a decreasing upper bound
on the unexplained share at every iteration and stopping early can only UNDERSTATE how reachable a target is.

Everything is restricted to the valid prefix tokens, the ones the action expert attends to, so the operator here is
M J for the mask M; M is an orthogonal projection, so (M J)^T = J^T M and the adjoint test still holds.

A reachability claim is worth nothing without a solver that provably converges on this operator, so the runner
always solves a target of the form `J xi` for a random image direction xi as well: that one is in range by
construction, and if CGNR does not drive its residual to zero then no conclusion about any other target stands.
"""

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .inversion import backbone, masked


def operators(policy, o, keep):
    """(J v, J^T w) at the clean observation, on the valid prefix tokens; both close over one linearisation point.

    The reverse-mode pullback is built once and reused: the linearisation point never moves, and rebuilding it per
    iteration would repeat the backbone's forward pass every time.
    """
    f, primals = backbone(policy, o)
    primals = tuple(primals)
    with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
        _, pullback = torch.func.vjp(f, *primals)

    def jv(v):
        with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
            return masked(torch.func.jvp(f, primals, tuple(v))[1], keep)

    def jt(w):
        with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
            return tuple(g.detach() for g in pullback(masked(tuple(w), keep)))

    return jv, jt


def dot(a, b):
    return float(sum((x.double() * y.double()).sum() for x, y in zip(a, b, strict=True)))


def norm(a):
    return dot(a, a) ** 0.5


def axpy(alpha, a, b):
    """alpha * a + b, tuple-wise."""
    return tuple(alpha * x + y for x, y in zip(a, b, strict=True))


def adjoint_test(jv, jt, like_in, like_out, seed=0):
    """<J v, w> against <v, J^T w> on random vectors: the one check that the two modes are the same operator.

    A vjp that does not match the jvp makes every normal-equation solve meaningless, and nothing else in this
    module would notice.
    """
    g = torch.Generator(device=like_in[0].device).manual_seed(seed)
    v = tuple(torch.randn(t.shape, device=t.device, dtype=t.dtype, generator=g) for t in like_in)
    w = tuple(torch.randn(t.shape, device=t.device, dtype=t.dtype, generator=g) for t in like_out)
    left, right = dot(jv(v), w), dot(v, jt(w))
    return {"forward": left, "adjoint": right,
            "rel_gap": abs(left - right) / max(abs(left), abs(right), 1e-30)}


def cgnr(jv, jt, target, like_in, iters=150, report=None):
    """min_x ||J x - target||_2 by conjugate gradients on the normal equations. One jvp and one vjp per iteration.

    Returns the trace: per iteration the relative residual ||J x - target|| / ||target||, the cosine between J x and
    the target, and ||x||. `J x` is carried along with the iterate rather than recomputed, so the trace costs
    nothing extra.
    """
    t_norm = norm(target)
    x = tuple(torch.zeros_like(t) for t in like_in)
    jx = tuple(torch.zeros_like(t) for t in target)
    r = jt(target)                                     # J^T (target - J x) at x = 0
    p, rr = r, dot(r, r)
    trace = []
    for it in range(iters):
        jp = jv(p)
        ap = jt(jp)
        pap = dot(p, ap)
        if pap <= 0 or rr <= 0:                        # exhausted in float32: the residual cannot decrease further
            break
        alpha = rr / pap
        x = axpy(alpha, p, x)
        jx = axpy(alpha, jp, jx)
        r = axpy(-alpha, ap, r)
        rr_new = dot(r, r)
        p = axpy(rr_new / rr, p, r)
        rr = rr_new

        resid = tuple(a - b for a, b in zip(jx, target, strict=True))
        jx_norm = norm(jx)
        row = {"it": it, "rel": norm(resid) / t_norm,
               "cos": dot(jx, target) / (jx_norm * t_norm) if jx_norm else 0.0,
               "x_norm": norm(x), "jx_norm": jx_norm}
        trace.append(row)
        if report and (it % report == 0 or it == iters - 1):
            print(f"    {it:4d}  rel {row['rel']:.6f}  cos {row['cos']:+.6f}  "
                  f"||Do|| {row['x_norm']:9.4g}  ||J Do|| {jx_norm:10.5g}", flush=True)
    return x, trace
