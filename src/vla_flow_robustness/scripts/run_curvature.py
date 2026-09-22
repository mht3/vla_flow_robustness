"""Curvature constants of the a priori bound at a study frame (GPU, float32; ~2 min per computed direction).

    python -m vla_flow_robustness.scripts.run_curvature --out results/curvature --clean results/flow_steps/clean.npz

Flavour (D) of frame_analysis/curvature, per condition: M_VLM along the perturbation's own image direction
u = Delta o / ||Delta o|| (a central difference of the backbone's jvp at the clean o, on an eps ladder), and per
flow step and draw M_zz, M_zc, M_cc along the directions row 0 and Delta c-hat take at the clean states, plus the
full-state ||delta_hat_k|| of row 0 that the envelope carries. Like row 0 (run_apriori), all of it is scale free in
the direction, so a ray or a patch direction is computed once and its sizes share it ("scaled": true in
conditions.json); the 8-bit operators are computed from their own o' - o. Nothing evaluates VLM(o') or the perturbed
flow: o' enters through o' - o only.

With --uniform, flavour (U) instead: the sup over directions of the three flow constants at the clean points by the
higher-order power method (from below), once per frame since it does not depend on the perturbation; written to
uniform.npz. It costs about 30 model evaluations per (step, draw).

Reuses the clean trajectory of a finished run_flow_steps, so the draws pair with every other run. Writes <id>.npz
(M_zz, M_zc, M_cc [N, n], first_order_norm [N+1, n]; with --store-response also vlm_response_<i>, the Hessian
response of the backbone in the layout of Context.tensors at batch 1) and conditions.json with ||Delta o||,
||Delta c-hat||, M_VLM and its ladder. A rerun completes an unfinished run.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from ..frame_analysis.apriori import context_tangent, image_tangent
from ..frame_analysis.clouds import frame_context, image_change, image_norm
from ..frame_analysis.conditions import FLOW_STEPS, SETS, coarse
from ..frame_analysis.curvature import directional_flow_constants, uniform_flow_constants, vlm_curvature
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..frame_analysis.observe import frame_rays, observe_condition
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from ..perturbations.patch_direction import load_directions
from .run_apriori import done, tangent_norm, unclipped, unit_direction
from .runs import start_run


def common(conditions):
    """The rays and the patch directions only: the families of the common-scale figures."""
    return [c for c in conditions if c["op"] in ("ray", "direction")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--clean", type=Path, required=True, help="clean.npz of a finished run_flow_steps")
    ap.add_argument("--n", type=int, default=64, help="draws the constants and the envelope are kept for")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--directions", type=Path, default=Path("results/patches/directions.npz"))
    ap.add_argument("--coarse", action="store_true", help="rays and patch directions at the 1-2-5 sizes only")
    ap.add_argument("--set", choices=sorted(SETS), help="a named condition set instead (e.g. the extra rays)")
    ap.add_argument("--common", action="store_true", help="the rays and patch directions only, no 8-bit operators")
    ap.add_argument("--uniform", action="store_true", help="flavour (U): the sup over directions, once per frame")
    ap.add_argument("--store-response", action="store_true",
                    help="also write the backbone's Hessian response vector (35 MB per condition; a diagnostic)")
    ap.add_argument("--iters", type=int, default=5, help="(U): outer alternations")
    ap.add_argument("--inner", type=int, default=4, help="(U): power steps on A_y per alternation")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--frame", default="object_t5_step40", help="a study frame in frame_analysis/frames")
    args = ap.parse_args()
    if args.n % args.batch:
        raise SystemExit("--n must be a multiple of --batch")

    exact_numerics()
    start_run(args.out, n=args.n, batch=args.batch, checkpoint=args.checkpoint, frame=args.frame, clean=args.clean)
    policy = load_policy(args.checkpoint)
    scene = FrameScene(StudyFrame.load(args.frame))
    clean = scene.render()
    o = policy.observe(scene.batch(clean))
    o_norm = image_norm(o)
    c = frame_context(policy, o, args.batch)
    with torch.no_grad():
        c1 = policy.context(o)                      # batch 1, the layout Delta c-hat is measured in
    stored = np.load(args.clean)["z"]
    if stored.shape[1] < args.n:
        raise SystemExit(f"{args.clean} holds {stored.shape[1]} draws, fewer than --n {args.n}")
    z = torch.as_tensor(stored[:, : args.n], device=policy.device)

    if args.uniform:
        parts = []
        for s in range(0, args.n, args.batch):
            parts.append(uniform_flow_constants(policy, c, z[:, s:s + args.batch], args.iters, args.inner, seed=s))
            print(f"draws {s + args.batch}/{args.n}  " + "  ".join(
                f"{k} max {parts[-1][k].max():.3g} median {np.median(parts[-1][k]):.3g}" for k in parts[-1]), flush=True)
        np.savez(args.out / "uniform.npz", **{k: np.concatenate([p[k] for p in parts], 1) for k in parts[0]})
        scene.close()
        return

    directions, rays = None, frame_rays(policy, scene, clean)

    def constants(tangent):
        """The (D) constants of one image tangent, the tangent's Delta c-hat norm and the backbone's curvature."""
        dc_hat = context_tangent(policy, o, tangent)
        norm = tangent_norm(c1, dc_hat)
        if not math.isfinite(norm) or norm == 0:
            raise SystemExit(f"Delta c-hat has norm {norm}: the tangent is zero or the jvp failed")
        flow = directional_flow_constants(policy, c, z, dc_hat)
        scale = float(torch.sqrt(sum((t.double() ** 2).sum() for t in tangent)))
        vlm = vlm_curvature(policy, o, tuple(t / scale for t in tangent), c1)
        return flow, norm, vlm

    units = {}
    meta_path = args.out / "conditions.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    conditions = SETS[args.set] if args.set else coarse(FLOW_STEPS) if args.coarse else FLOW_STEPS
    for cond in common(conditions) if args.common else conditions:
        if done(meta.get(cond["id"]), cond, args.out):
            continue
        if cond["op"] == "direction":
            if not args.directions.exists():
                print(f"{cond['id']:<22} skipped: no {args.directions}", flush=True)
                continue
            if directions is None:
                directions = load_directions(args.directions)
                sha1 = hashlib.sha1(args.directions.read_bytes()).hexdigest()
            cond = {**cond, "directions_sha1": sha1}
        o_prime = observe_condition(policy, scene, clean, cond, directions, rays)      # the image o', never VLM(o')
        du = image_change(o, o_prime)
        if du == 0:
            print(f"{cond['id']:<22} skipped: ||Delta o|| = 0, the level is below the image quantisation", flush=True)
            continue
        u = unit_direction(o, cond, directions, rays)
        tangent = image_tangent(o, o_prime)
        scaled = u is not None and unclipped(o, u, cond["level"]) and float(torch.sqrt(sum(
            ((dt - cond["level"] * du_) ** 2).sum() for dt, du_ in zip(tangent, u, strict=True)))) <= 2e-5
        if scaled:                              # o' - o is level * u: the same directions, row 0 times the level
            key = (cond["op"], cond.get("ray", cond.get("direction")))
            if key not in units:
                units[key] = constants(u)
            flow, norm, vlm = units[key]
            flow = {**flow, "first_order_norm": cond["level"] * flow["first_order_norm"]}
            norm = cond["level"] * norm
        else:
            flow, norm, vlm = constants(tangent)
        response = ({f"vlm_response_{i}": t.detach().cpu().numpy() for i, t in enumerate(vlm["response"])}
                    if args.store_response else {})
        np.savez(args.out / f"{cond['id']}.npz", **{k: v.astype(np.float32) for k, v in flow.items()}, **response)
        meta[cond["id"]] = {**cond, "du_norm": du, "du_rel": du / o_norm, "dc_hat_norm": norm, "scaled": scaled,
                            "M_VLM": vlm["M_VLM"], "M_VLM_max": vlm["M_VLM_max"], "vlm_eps": list(vlm["eps"]),
                            "vlm_gap": vlm["gap"], "vlm_ladder": vlm["ladder"]}
        meta_path.write_text(json.dumps(meta, indent=1))
        med = {k: float(np.median(flow[k][1:])) for k in ("M_zz", "M_zc", "M_cc")}
        mx = {k: float(flow[k].max()) for k in ("M_zz", "M_zc", "M_cc")}
        print(f"{cond['id']:<22} ||Delta o|| {du:9.3f}  M_VLM {vlm['M_VLM']:9.3g} (eps {vlm['eps']}, gap {vlm['gap']:.2g})"
              f"  M_zz {med['M_zz']:.3g}/{mx['M_zz']:.3g}  M_zc {med['M_zc']:.3g}/{mx['M_zc']:.3g}"
              f"  M_cc {med['M_cc']:.3g}/{mx['M_cc']:.3g} (median/max){'  (scaled)' if scaled else ''}", flush=True)
    scene.close()


if __name__ == "__main__":
    main()
