"""Is a bad context direction reachable from image space? Optimize a pixel change through the VLM.

The isotropy experiment perturbs the context directly: `c + w` for a Gaussian `w` rescaled to the operator norm the
real perturbation produces. That `w` is spread across the whole K/V block structure (F/op ~ 57) where every real
image change we have measured is near-rank-1 (F/op <= 2.5), and it shifts the action distribution far more. The
objection to that experiment is that `c + w` may not be a context the world can produce.

Since c = f(o) with f the VLM, the question is answerable directly. Fix the bad direction `Delta c_bad` and solve

    Delta o* = argmin ||f(o + Delta o) - f(o) - Delta c_bad||_F^2 / ||Delta c_bad||_F^2,   o + Delta o in [-1, 1],

optionally inside a budget ||Delta o||_2 <= B, by gradient descent through the backbone. The clamp is the physical
constraint: the search is over images, not over arbitrary tensors. If the optimum leaves a large residual even with
the whole valid pixel range available, the direction is unreachable and the isotropy experiment is measuring a
region of context space the camera cannot address.

Everything is restricted to the valid prefix tokens, as `context.layers` does, so norms here and there agree.
"""

from dataclasses import replace

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


def bad_direction(policy, c, target_op, seed=0):
    """The isotropy experiment's op-matched Gaussian draw 0, rescaled to `target_op`, at batch row 0.

    Reproduces `run_context_isotropy` exactly: the same seed, the same first draw, the same padding mask, and the
    same row-0 calibration of the scale -- drawn at `c`'s batch shape because the CUDA generator's output depends
    on the shape it fills, then sliced to row 0.
    """
    keep = c.pad[0].bool().view(1, 1, -1, 1)
    gen = torch.Generator(device=policy.device).manual_seed(seed)
    w = tuple(torch.randn(t.shape, device=t.device, dtype=t.dtype, generator=gen) * keep for t in c.tensors)
    scale = target_op / block_norms(w, c.pad)["op"]
    return tuple((scale * t[:1]).contiguous() for t in w)


def block_norms(delta, pad):
    """||.||_F and ||.||_op of a context change in `Context.tensors` layout, on the valid tokens of batch row 0.

    Mirrors `context.context_change`: op is the largest spectral norm of any single K or V block, which is the
    spectral norm of the block-diagonal assembly, and fro is the norm of the whole vectorized change.
    """
    keep = pad[0].bool()
    fro2, op = 0.0, 0.0
    for t in delta:
        m = t[0][:, keep].transpose(0, 1).flatten(1).double()
        fro2 += float((m ** 2).sum())
        op = max(op, float(torch.linalg.matrix_norm(m, ord=2)))
    return {"fro": fro2 ** 0.5, "op": op, "fro_over_op": fro2 ** 0.5 / op if op else float("nan")}


def masked(delta, keep):
    """A context change with the padded token positions zeroed, so it lives where `block_norms` measures."""
    return tuple(t * keep for t in delta)


def backbone(policy, o):
    """f restricted to the camera slots: images -> Context.tensors at batch 1, everything else held at o."""
    cams = o.cameras

    def f(*images):
        slots = list(o.images)
        for slot, x in zip(cams, images, strict=True):
            slots[slot] = x
        return policy.context(replace(o, images=tuple(slots))).tensors

    return f, [o.images[i] for i in cams]


def effective(base, raw, budget):
    """The perturbation the camera actually applies: projected into the budget ball, then clipped to a valid image.

    Returned as the realised `Delta o` per camera, so every norm reported is of a change that a real image could
    carry -- not of the unconstrained search variable.
    """
    d = raw
    if budget is not None:
        n = torch.sqrt(sum((x.double() ** 2).sum() for x in d))
        if float(n) > budget:
            d = [x * (budget / n).to(x.dtype) for x in d]
    return [(b + x).clamp(-1.0, 1.0) - b for b, x in zip(base, d, strict=True)]


OBJECTIVES = ("ls", "cos", "fro")


def objective(kind, dc, dc_bad, tgt):
    """The loss to descend, and the scalar the run is judged by (larger is better for cos and fro).

    ls   the least-squares form as posed: ||Delta c - Delta c_bad||^2 / ||Delta c_bad||^2. Its optimum can be
         Delta o = 0 whenever the reachable set is nearly orthogonal to the target, which is a real answer but
         tells us nothing about how close the DIRECTION comes.
    cos  the angle alone, which is what reachability means: the scale of Delta c is free, since Delta o can be
         rescaled. After an optimal rescale the ls residual is sqrt(1 - cos^2), so cos gives the ls answer too.
    fro  ||Delta c||_F under the budget, ignoring the target: the largest context change a camera change of this
         size can produce at all. Its F/op says whether an optimized image change can be SPREAD like the target,
         which is the property the direction-agnostic bound would have to cover.
    """
    dot = sum((a * b).sum() for a, b in zip(dc, dc_bad, strict=True))
    fro2 = sum((a ** 2).sum() for a in dc)
    if kind == "ls":
        return sum(((a - b) ** 2).sum() for a, b in zip(dc, dc_bad, strict=True)) / tgt ** 2, None
    if kind == "cos":
        cos = dot / (torch.sqrt(fro2.clamp_min(1e-24)) * tgt)
        return -cos, cos
    return -torch.sqrt(fro2) / tgt, torch.sqrt(fro2)


def invert(policy, o, dc_bad, keep, budget=None, steps=300, lr=0.002, kind="cos", report=None):
    """Gradient descent on the pixel change. Returns the best `Delta o` found and the trace.

    `lr` decays on a cosine to zero. The iterate kept is the best one by the objective's own score, and every
    quantity is evaluated at the REALISED `Delta o` -- projected into the budget ball and clipped to a valid
    image -- never at the raw search variable, so nothing reported describes a change a camera could not make.
    """
    f, base = backbone(policy, o)
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        c0 = tuple(t.detach() for t in f(*base))
    tgt = sum(float((t.double() ** 2).sum()) for t in dc_bad) ** 0.5

    raw = [torch.zeros_like(b, requires_grad=True) for b in base]
    if kind != "ls":                      # cos and fro are flat at Delta o = 0; break the symmetry
        g = torch.Generator(device=base[0].device).manual_seed(0)
        with torch.no_grad():
            for x in raw:
                x.add_(torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=g) * 1e-3)
    opt = torch.optim.Adam(raw, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    best, best_d, trace = -float("inf"), None, []

    for it in range(steps):
        opt.zero_grad(set_to_none=True)
        d = effective(base, raw, budget)
        with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
            dc = masked(tuple(a - b for a, b in zip(f(*[b + x for b, x in zip(base, d, strict=True)]), c0,
                                                    strict=True)), keep)
            loss, _ = objective(kind, dc, dc_bad, tgt)
            loss.backward()
        opt.step()
        sched.step()

        with torch.no_grad():
            got = sum(float((t.double() ** 2).sum()) for t in dc) ** 0.5
            dot = sum(float((a.double() * b.double()).sum()) for a, b in zip(dc, dc_bad, strict=True))
            cos = dot / (got * tgt) if got else 0.0
            res = sum(float(((a - b).double() ** 2).sum()) for a, b in zip(dc, dc_bad, strict=True)) ** 0.5
            du = float(torch.sqrt(sum((x.double() ** 2).sum() for x in d)))
            row = {"it": it, "rel": res / tgt, "cos": cos, "dc_fro": got, "du": du,
                   "du_inf": max(float(x.abs().max()) for x in d)}
            trace.append(row)
            score = {"ls": -res / tgt, "cos": cos, "fro": got}[kind]
            if score > best:
                best, best_d = score, [x.detach().clone() for x in d]
        if report and (it % report == 0 or it == steps - 1):
            print(f"    {it:4d}  rel {row['rel']:.4f}  cos {cos:+.5f}  ||Dc||_F {got:10.4g}"
                  f"  ||Do|| {du:8.3f}  ||Do||_inf {row['du_inf']:.4f}", flush=True)
    if best_d is None:
        best_d = [torch.zeros_like(b) for b in base]
    return best_d, trace


def perturbed(o, d):
    """o with the camera slots moved by `d`, clipped to the valid image range."""
    slots = list(o.images)
    for slot, x in zip(o.cameras, d, strict=True):
        slots[slot] = (o.images[slot] + x).clamp(-1.0, 1.0)
    return replace(o, images=tuple(slots))
