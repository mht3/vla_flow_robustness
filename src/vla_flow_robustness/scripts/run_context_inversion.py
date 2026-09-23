"""Can a pixel change reach the bad context direction? (GPU)

    python -m vla_flow_robustness.scripts.run_context_inversion \
        --out results/<model>/<frame>/context_inversion --frame spatial_t0_step20 --sizes 5 20 100

For each size the isotropy experiment ran, this takes ITS bad direction -- the op-matched Gaussian draw 0, the one
whose norms appear in the row title of context_isotropy_op_<size>.pdf -- and optimizes a camera change through the
VLM to reproduce it:

    Delta o* = argmin ||f(o + Delta o) - f(o) - Delta c_bad||_F^2,     o + Delta o in [-1, 1].

Two budgets per size:

  clamp     no constraint but the valid pixel range. This is the most any camera could do, so a large residual
            here means the direction is unreachable, full stop.
  matched   ||Delta o||_2 <= the ||Delta o|| the real brightness perturbation of that size uses. This is the fair
            comparison: the same size of image change, spent optimally instead of on brightness.

Each result is then pushed through the action expert on the shared noise, so the three W2 values -- real
brightness, the bad context direction itself, and the optimized image change -- are directly comparable.

Writes inversion.json (metrics), trace.json (the optimization traces) and deltas.npz (the Delta o found).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..frame_analysis.clouds import frame_context, image_change, image_norm, solve
from ..frame_analysis.conditions import ray_condition
from ..frame_analysis.context import context_change, layers
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..frame_analysis.inversion import bad_direction, block_norms, invert, masked, perturbed
from ..frame_analysis.observe import frame_rays, observe_condition
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from ..robustness_bound.transport import executed, transport
from .run_flow_steps import NOISE_DRAWS, NOISE_SEED
from .runs import start_run


def flatten(d):
    """The per-camera Delta o as one float32 row, the layout deltas.npz stores."""
    return torch.cat([x.flatten() for x in d]).float().cpu().numpy()


def unflatten(row, shapes, device):
    """`flatten` inverted, back to one tensor per camera slot."""
    out, at = [], 0
    for shape in shapes:
        n = int(np.prod(shape))
        out.append(torch.as_tensor(row[at:at + n], device=device).view(*shape).float())
        at += n
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sizes", type=float, nargs="*", default=[5.0, 20.0, 100.0])
    ap.add_argument("--jobs", nargs="*", default=["cos:matched", "cos:clamp", "fro:matched", "ls:matched"],
                    help="objective:budget pairs. Objectives: cos (the angle to the bad direction, which is what "
                         "reachability means), fro (the largest ||Delta c||_F the budget can buy, whose F/op says "
                         "whether an optimized image change can be spread), ls (the least-squares form as posed). "
                         "Budgets: matched (||Delta o|| of the real brightness perturbation) or clamp (the valid "
                         "pixel range alone).")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--draws", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--report", type=int, default=25)
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--frame", default="spatial_t0_step20")
    args = ap.parse_args()

    exact_numerics()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [tuple(j.split(":")) for j in args.jobs]
    start_run(args.out, sizes=list(args.sizes), jobs=list(args.jobs), steps=args.steps, lr=args.lr,
              draws=args.draws, batch=args.batch, checkpoint=args.checkpoint, frame=args.frame)
    policy = load_policy(args.checkpoint)
    scene = FrameScene(StudyFrame.load(args.frame))
    clean = scene.render()
    o = policy.observe(scene.batch(clean))
    rays = frame_rays(policy, scene, clean)
    o_norm = image_norm(o)
    print(f"||o|| = {o_norm:.4f}", flush=True)

    # ---- phase 1: the real perturbation at each size, and the bad direction it defines
    c = frame_context(policy, o, args.batch)
    c_layers = layers(c)
    keep = c.pad[0].bool().view(1, 1, -1, 1)
    real, targets = {}, {}
    for size in args.sizes:
        tag = f"{size:g}"
        o_p = observe_condition(policy, scene, clean, ray_condition("brightness", size), None, rays)
        c_p = frame_context(policy, o_p, args.batch)
        dc = context_change(c_layers, layers(c_p))
        real[tag] = {"du_norm": image_change(o, o_p), **dc, "fro_over_op": dc["fro"] / dc["op"]}
        targets[tag] = bad_direction(policy, c, dc["op"])
        del c_p
        torch.cuda.empty_cache()
        got = block_norms(targets[tag], c.pad)
        print(f"size {tag:>4}: real ||Do|| {real[tag]['du_norm']:8.3f}  ||Dc||_F {dc['fro']:9.4g}  "
              f"||Dc||_op {dc['op']:8.4g}  F/op {real[tag]['fro_over_op']:.3f}   ||  "
              f"bad ||Dc||_F {got['fro']:9.4g}  ||Dc||_op {got['op']:8.4g}  F/op {got['fro_over_op']:.2f}",
              flush=True)
    pad = c.pad
    del c, c_layers
    torch.cuda.empty_cache()

    # ---- phase 2: optimize a pixel change towards each bad direction
    # Checkpointed per job: each one is minutes of GPU time, and a rerun should not repeat the finished ones.
    shapes = [tuple(o.images[i].shape) for i in o.cameras]
    deltas_path, trace_path = args.out / "deltas.npz", args.out / "trace.json"
    found = {k: unflatten(v, shapes, policy.device) for k, v in
             (dict(np.load(deltas_path)).items() if deltas_path.exists() else ())}
    traces = json.loads(trace_path.read_text()) if trace_path.exists() else {}
    for size in args.sizes:
        tag = f"{size:g}"
        for kind, mode in jobs:
            key = f"{tag}_{kind}_{mode}"
            if key in found:
                print(f"\n  size {tag} / maximize {kind} / {mode}: done", flush=True)
                continue
            budget = None if mode == "clamp" else real[tag]["du_norm"]
            print(f"\n  size {tag} / maximize {kind} / budget "
                  f"{'the valid pixel range' if budget is None else f'||Do|| <= {budget:.4f}'}", flush=True)
            d, trace = invert(policy, o, targets[tag], keep, budget, args.steps, args.lr, kind, args.report)
            found[key], traces[key] = d, trace
            np.savez_compressed(deltas_path, **{k: flatten(v) for k, v in found.items()})
            trace_path.write_text(json.dumps(traces, indent=1))
            torch.cuda.empty_cache()

    # ---- phase 3: norms and action clouds for everything, on the shared noise
    print("\n  clouds", flush=True)
    c = frame_context(policy, o, args.batch)
    z0 = policy.noise(NOISE_DRAWS, NOISE_SEED)[: args.draws]
    clouds = {"clean": solve(policy, o, z0, args.batch, c)}
    base = executed(clouds["clean"])

    def cloud_stats(key, arr):
        clouds[key] = arr
        t = transport(base, executed(arr))
        return {k: float(v) for k, v in t.items()}

    out = {}
    for size in args.sizes:
        tag = f"{size:g}"
        o_p = observe_condition(policy, scene, clean, ray_condition("brightness", size), None, rays)
        c_p = frame_context(policy, o_p, args.batch)
        entry = {"real": {**real[tag], **cloud_stats(f"real_{tag}", solve(policy, o_p, z0, args.batch, c_p))}}
        del c_p
        torch.cuda.empty_cache()

        dcb = targets[tag]
        c_bad = c.with_tensors(tuple(a + b.expand(args.batch, *b.shape[1:]) for a, b in zip(c.tensors, dcb, strict=True)))
        entry["bad"] = {**block_norms(dcb, pad),
                        **cloud_stats(f"bad_{tag}", solve(policy, o, z0, args.batch, c_bad))}
        del c_bad
        torch.cuda.empty_cache()

        for kind, mode in jobs:
            d = found[f"{tag}_{kind}_{mode}"]
            o_o = perturbed(o, d)
            c_o = frame_context(policy, o_o, args.batch)
            dc = masked(c.change(c_o), keep)
            dc0 = tuple(t[:1] for t in dc)
            res = sum(float(((a[:1] - b).double() ** 2).sum()) for a, b in zip(dc, dcb, strict=True)) ** 0.5
            dot = sum(float((a[:1].double() * b.double()).sum()) for a, b in zip(dc, dcb, strict=True))
            n = block_norms(dc0, pad)
            tb = block_norms(dcb, pad)
            cos = dot / (n["fro"] * tb["fro"]) if n["fro"] else 0.0
            entry[f"{kind}_{mode}"] = {"du_norm": image_change(o, o_o), "du_rel": image_change(o, o_o) / o_norm,
                                       "du_inf": max(float(x.abs().max()) for x in d), **n,
                                       "rel_residual": res / tb["fro"], "cos": cos,
                                       "rel_after_rescale": (1.0 - cos ** 2) ** 0.5,
                                       "fro_of_target": n["fro"] / tb["fro"],
                                       **cloud_stats(f"opt_{tag}_{kind}_{mode}",
                                                     solve(policy, o_o, z0, args.batch, c_o))}
            del c_o
            torch.cuda.empty_cache()
        out[tag] = entry

        r, b = entry["real"], entry["bad"]
        print(f"\nsize {tag}", flush=True)
        print(f"  {'':<14} {'||Do||':>9} {'||Dc||_F':>10} {'||Dc||_op':>10} {'F/op':>7} {'cos':>8} "
              f"{'rel res':>8} {'W2':>9}", flush=True)
        print(f"  {'brightness':<14} {r['du_norm']:9.3f} {r['fro']:10.4g} {r['op']:10.4g} "
              f"{r['fro_over_op']:7.2f} {'':>8} {'':>8} {r['W2']:9.4g}", flush=True)
        print(f"  {'bad Dc':<14} {'--':>9} {b['fro']:10.4g} {b['op']:10.4g} {b['fro_over_op']:7.2f} "
              f"{1.0:8.5f} {0.0:8.4f} {b['W2']:9.4g}", flush=True)
        for kind, mode in jobs:
            e = entry[f"{kind}_{mode}"]
            print(f"  {kind + ' ' + mode:<14} {e['du_norm']:9.3f} {e['fro']:10.4g} {e['op']:10.4g} "
                  f"{e['fro_over_op']:7.2f} {e['cos']:+8.5f} {e['rel_residual']:8.4f} {e['W2']:9.4g}", flush=True)

    (args.out / "inversion.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(args.out / "clouds.npz", **clouds)
    scene.close()


if __name__ == "__main__":
    main()
