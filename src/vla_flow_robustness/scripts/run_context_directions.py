"""Synthetic context directions at the matched ||Delta c||_F of run_context_shift: random and worst case (GPU).

    python -m vla_flow_robustness.scripts.run_context_directions \
        --out results/pi05_libero_finetuned/spatial_t0_step20/context_directions \
        --matched results/pi05_libero_finetuned/spatial_t0_step20/context_shift --frame spatial_t0_step20

run_context_shift samples six IMAGE families at 30 matched context-change sizes. This stage perturbs the context
itself, c' = c + t u with ||u||_F = 1 on the valid prefix tokens, at the same 30 sizes t = ||Delta c||_F, along:

  random_s<i>  u = g / ||g||_F for an isotropic Gaussian g on the valid tokens, seeds 0..--random-1: the kind of
               draw behind the "Gaussian context" of the paper's Figs. 2-3 (not the same numbers: the CUDA
               generator's output depends on the shape it fills). A normalised isotropic Gaussian IS a uniformly
               random direction.
  worst        the unit Delta c that maximises the first-order shared-noise shift E ||A(z_0) Delta c||^2, i.e. the
               top eigenvector of E[A^T A]. A = sum_l S T_{N,l+1} J^c_l is the linearised context -> executed-action
               map (70 x 5,271,552 on this frame), different per noise draw; the per-draw worst is sigma_max(A). It
               is found by power iteration with exact products: A u by a jvp through the clean chain, A^T y by the
               adjoint chain of operator_norms (response / response_t), averaged over --worst-draws draws.

Each condition records the same fields as run_context_shift (paired RMS, W2 by optimal assignment, the transport
split, ||Delta c||_F and ||Delta c||_op), so make_context_shift can draw them beside the image families. It also writes
directions.json with each direction's first-order gain (E ||A u||^2)^(1/2) on the power-iteration draws, the number
the measured W2 / ||Delta c||_F should approach at small t.

A rerun resumes: finished conditions are skipped; the directions are rebuilt deterministically from their seeds.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..frame_analysis.clouds import frame_context, solve
from ..frame_analysis.context import context_change, layers
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..frame_analysis.operator_norms import CleanFlow, select
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from ..robustness_bound.transport import executed, transport
from .runs import start_run


def valid_mask(c):
    return c.pad[0].bool().view(1, 1, -1, 1).to(c.tensors[0].dtype)


def unit(u):
    n = torch.sqrt(sum((t.double() ** 2).sum() for t in u))
    return tuple(t / n.to(t.dtype) for t in u)


def gaussian_direction(c1, seed):
    """A unit isotropic Gaussian direction on the valid prefix tokens, batch-1 layout."""
    gen = torch.Generator(device=c1.tensors[0].device).manual_seed(seed)
    keep = valid_mask(c1)
    return unit(tuple(torch.randn(t.shape, device=t.device, dtype=t.dtype, generator=gen) * keep for t in c1.tensors))


@torch.no_grad()
def first_order(policy, c, z, u):
    """A(z_0) u for every draw of the batch: [B, 70], the executed first-order response to the context tangent u."""
    flow = CleanFlow(policy, c, z)
    du = tuple(t.expand(c.batch, *t.shape[1:]).contiguous() for t in u)
    d = torch.zeros_like(z[0])
    with sdpa_kernel(SDPBackend.MATH):
        for k in range(policy.N):
            d = flow.jvp(k, d, du)
    return select(d)


@torch.no_grad()
def adjoint(policy, c, z, y):
    """sum over the batch of A(z_0)^T y (y a selected state [B, chunk, 32]), batch-1 context layout."""
    flow = CleanFlow(policy, c, z)
    lam, acc = select(y), None
    with sdpa_kernel(SDPBackend.MATH):
        for k in range(policy.N - 1, -1, -1):
            lam, gc = flow.vjp(k, lam)
            acc = gc if acc is None else tuple(a + g for a, g in zip(acc, gc, strict=True))
    return tuple(g.sum(0, keepdim=True) for g in acc)


def gain(policy, c, zs, u):
    """(E ||A u||^2)^(1/2) over the draws of the batches zs."""
    sq = [first_order(policy, c, z, u).flatten(1).double().pow(2).sum(1) for z in zs]
    return float(torch.cat(sq).mean().sqrt())


def worst_direction(policy, c, zs, keep, iters, tol=1e-5, seed=0):
    """Top eigenvector of E[A^T A] over the draws of zs by power iteration: u <- sum_i A_i^T A_i u / ||.||, stopped
    once the gain estimate moves by less than `tol` (relative) between iterations. Approached from below."""
    u = gaussian_direction(c_row0(c), seed + 1000)
    history = []
    for it in range(iters):
        acc = None
        for z in zs:
            g = adjoint(policy, c, z, first_order(policy, c, z, u))
            acc = g if acc is None else tuple(a + b for a, b in zip(acc, g, strict=True))
        acc = tuple(a * keep for a in acc)
        lam = float(torch.sqrt(sum((a.double() ** 2).sum() for a in acc)) / sum(z.shape[1] for z in zs))
        history.append(lam ** 0.5)                         # ||E A^T A u|| -> lambda_max, gain = sqrt(lambda)
        u = unit(acc)
        print(f"  worst direction: iteration {it + 1}/{iters}  gain estimate {history[-1]:.5g}", flush=True)
        if len(history) > 1 and abs(history[-1] - history[-2]) <= tol * history[-1]:
            break
    return u, history


def c_row0(c):
    return c.with_tensors(tuple(t[:1].contiguous() for t in c.tensors))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--matched", type=Path, required=True, help="the run_context_shift folder whose targets to match")
    ap.add_argument("--random", type=int, default=3, help="independent random directions")
    ap.add_argument("--worst-draws", type=int, default=16, help="draws E[A^T A] is averaged over")
    ap.add_argument("--worst-batch", type=int, default=8)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--draws", type=int, default=512)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--frame", default="spatial_t0_step20")
    args = ap.parse_args()

    exact_numerics()
    start_run(args.out, matched=str(args.matched.resolve()), random=args.random, worst_draws=args.worst_draws,
              iters=args.iters, draws=args.draws, batch=args.batch, checkpoint=args.checkpoint, frame=args.frame)
    (args.out / "clouds").mkdir(exist_ok=True)
    targets = json.loads((args.matched / "targets.json").read_text())["targets"]
    policy = load_policy(args.checkpoint)
    scene = FrameScene(StudyFrame.load(args.frame))
    o = policy.observe(scene.batch(scene.render()))
    scene.close()

    # the directions, on the clean trajectories of the first --worst-draws draws (the run's own noise, seed 0)
    cw = frame_context(policy, o, args.worst_batch)
    keep = valid_mask(cw)
    z0 = policy.noise(args.draws, 0)
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        zs = [policy.sample(cw, z0[s:s + args.worst_batch])[0]
              for s in range(0, args.worst_draws, args.worst_batch)]
    directions = {f"random_s{i}": gaussian_direction(c_row0(cw), i) for i in range(args.random)}
    info_path = args.out / "directions.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    worst, history = worst_direction(policy, cw, zs, keep, args.iters)
    directions["worst"] = worst
    for name, u in directions.items():
        info[name] = {"first_order_gain": gain(policy, cw, zs, u)}
    info["worst"]["power_history"] = history
    info_path.write_text(json.dumps(info, indent=1))
    print("first-order gains (E ||A u||^2)^(1/2): " + ", ".join(f"{k} {v['first_order_gain']:.4g}"
                                                                for k, v in info.items()), flush=True)
    del cw, zs
    torch.cuda.empty_cache()

    # shared-noise clouds at the matched sizes, the context perturbed directly: c' = c + t u
    c = frame_context(policy, o, args.batch)
    kv = layers(c)
    a = executed(solve(policy, o, z0, args.batch, c))
    log = args.out / "conditions.jsonl"
    done = set()
    if log.exists():                    # drop a torn last line of a killed run and redo that condition
        good = []
        for line in log.read_text().splitlines():
            try:
                done.add(json.loads(line)["id"])
                good.append(line)
            except (json.JSONDecodeError, KeyError):
                pass
        log.write_text("".join(g + "\n" for g in good))
    for name, u in directions.items():
        for k, t in enumerate(targets):
            cid = f"cd_{name}_{k:02d}"
            if cid in done:
                continue
            start = time.time()
            c_prime = c.with_tensors(tuple(x + t * d for x, d in zip(c.tensors, u, strict=True)))
            a_prime = executed(solve(policy, o, z0, args.batch, c_prime))
            dc = context_change(kv, layers(c_prime))
            del c_prime
            tr = transport(a, a_prime)
            row = {"id": cid, "family": name, "k": k, "target_dc": float(t), "control": False, "du_norm": None,
                   "dc_fro": dc["fro"], "dc_fro_rel": dc["fro_rel"], "dc_op": dc["op"],
                   "dc_vs_target": dc["fro"] / t, "paired_rms": float(tr["C"]), "w2": float(tr["W2"]),
                   "mean_shift": tr["mean"], "shape_w2": tr["D"], "coupling_excess": tr["E"],
                   "repaired": tr["repaired"]}
            np.savez_compressed(args.out / "clouds" / f"{cid}.npz", a=a_prime.astype(np.float32))
            with log.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"{cid:<20} ||Delta c||_F {dc['fro']:9.4g} (target {t:9.4g})  op {dc['op']:8.4g}  "
                  f"W2 {row['w2']:.4g}  W2/||dc|| {row['w2'] / dc['fro']:.4g}  repaired {row['repaired']:.2f}  "
                  f"({time.time() - start:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
