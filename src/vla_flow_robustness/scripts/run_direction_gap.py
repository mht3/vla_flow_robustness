"""The directional-vs-worst-case curvature gap at a study frame (GPU, paper draft 15).

    python -m vla_flow_robustness.scripts.run_direction_gap --out results/<model>/<frame>/direction_gap \
        --full results/<model>/<frame>/flow_steps_full --frame spatial_t0_step20

Two rungs of the same bound (eq. 41), differing only in the flow-curvature constant M_flow of eq. 38:

    M_dir   joint_flow_curvature  -- the BEST case: the curvature in exactly the direction the perturbation takes,
            v_k = [delta_k; Delta c] / ||Delta x_k||, maxed over a grid of interpolation points s along the
            segment x_k + s Delta x_k (eq. 65). The direction is fixed; the grid search is over s alone.
    M_ball  ball_flow_curvature   -- the WORST case: the largest singular value of the joint Hessian bilinear map,
            the sup over ALL unit joint directions. It ignores which direction we care about, and is computed once
            per frame because it does not depend on the perturbation.

The point of the comparison: the worst-case direction may be nowhere near the direction of interest, and the gap
between the two bounds says how much that costs. Neither is an a priori certificate -- M_dir uses the realized
perturbed trajectory, and M_ball is a power-iteration estimate approached from below.

Needs a finished `run_flow_steps --full-state` (--full) for its clean.npz, whose z is the FULL 50 x 32 flow state of
eq. 37 (the ordinary run stores only the 7 executed action dims). The per-condition z_prime in that folder is read
only by --realized-direction; the a priori default builds delta_k from the clean states alone, so it can be run at
any size, including ones no full-state run covers (--sizes-from). Writes <id>.npz (M_dir [N, draws]), ball.npz (M_ball
[N, draws]) and conditions.json. A rerun completes an unfinished run.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..frame_analysis.apriori import apriori_states, context_tangent, image_tangent
from ..frame_analysis.clouds import frame_context, image_change, image_norm
from ..frame_analysis.conditions import SETS, ray_condition
from ..frame_analysis.curvature import S_GRID, ball_flow_curvature, joint_flow_curvature
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..frame_analysis.observe import frame_rays, observe_condition
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from .runs import start_run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--full", type=Path, required=True,
                    help="a finished run_flow_steps --full-state (clean.npz + <id>.npz with z_prime)")
    ap.add_argument("--set", default="main6", choices=sorted(SETS))
    ap.add_argument("--sizes-from", type=Path, default=None,
                    help="a run_flow_steps conditions.json. Run exactly the ray conditions it holds for --families "
                         "instead of --set, so every size the figures draw carries a constant rather than the seven "
                         "of conditions.GAP_SIZES -- the bound is otherwise a six-segment polyline through a curve. "
                         "Only the a priori direction can use this: the realized one needs a full-state run of the "
                         "same conditions.")
    ap.add_argument("--families", nargs="*", default=None,
                    help="with --sizes-from, the ray families to take (default: all of them)")
    ap.add_argument("--min-level", type=float, default=0.01,
                    help="with --sizes-from, the smallest nominal size to run (default: the smallest the figures "
                         "draw). Below it the measured shift is at the float32 floor")
    ap.add_argument("--max-level", type=float, default=250.0,
                    help="with --sizes-from, the largest nominal size to run (default: the largest drawn)")
    ap.add_argument("--only", nargs="*", default=None,
                    help="run only these condition ids (e.g. ray_brightness_0.01)")
    ap.add_argument("--n", type=int, default=16, help="draws the constants are kept for. The constant enters the bound inside E[z_0] and is reduced by a max, so it needs far fewer draws than the first-order term; cost is linear in n / batch")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--ball-draws", type=int, default=16,
                    help="draws for the ball. It is perturbation-independent and only ever enters as a max over "
                         "draws, so it needs far fewer than the directional constant")
    ap.add_argument("--ball-batch", type=int, default=4,
                    help="batch for the ball: forward-over-reverse holds several copies of the full "
                         "K/V cache, so it needs a much smaller batch than the directional constant")
    ap.add_argument("--iters", type=int, default=5, help="ball: outer alternations per restart")
    ap.add_argument("--inner", type=int, default=4, help="ball: power steps on A_y per alternation")
    ap.add_argument("--skip-ball", action="store_true")
    ap.add_argument("--realized-direction", dest="apriori_direction", action="store_false", default=True,
                    help="build v_k from the REALIZED Delta c and delta_k (eq. 38 as printed, which is eq. 65's "
                         "M-hat^post) instead of the a priori proxies Delta c-hat = J_VLM Delta o and row 0's "
                         "delta-hat_k. The a priori pair is the DEFAULT: it needs no perturbed model evaluation "
                         "and is measured free -- median ratio 1.000 to the realized one for ||Delta o|| <= 1.")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--frame", default="spatial_t0_step20")
    args = ap.parse_args()
    if args.n % args.batch or args.ball_draws % args.ball_batch:
        raise SystemExit("--n must be a multiple of --batch, --ball-draws of --ball-batch")

    exact_numerics()
    args.out.mkdir(parents=True, exist_ok=True)
    # `direction` is the parameter that most needs recording: the a priori and the realized direction give
    # different M_dir for the same condition id, so without it a rerun would silently resume one folder under the
    # other and leave conditions.json mixing both with no way to tell which is which.
    start_run(args.out, n=args.n, batch=args.batch, checkpoint=args.checkpoint, frame=args.frame,
              full=str(Path(args.full).resolve()), s_grid=list(S_GRID), iters=args.iters, inner=args.inner,
              direction="apriori" if args.apriori_direction else "realized", ball_draws=args.ball_draws)
    policy = load_policy(args.checkpoint)
    scene = FrameScene(StudyFrame.load(args.frame))
    clean = scene.render()
    o = policy.observe(scene.batch(clean))
    o_norm = image_norm(o)
    c = frame_context(policy, o, args.batch)
    rays = frame_rays(policy, scene, clean)

    stored = np.load(args.full / "clean.npz")["z"]
    if stored.shape[1] < args.n:
        raise SystemExit(f"{args.full}/clean.npz holds {stored.shape[1]} draws, fewer than --n {args.n}")
    if stored.shape[-1] != 32:
        raise SystemExit(f"{args.full}/clean.npz is {stored.shape[-1]}-channel: the FULL 32-channel state is needed")
    z = torch.as_tensor(stored[:, : args.n], device=policy.device)

    ball_path = args.out / "ball.npz"
    if not args.skip_ball and not ball_path.exists():
        print(f"ball: sup over all unit joint directions (once per frame, "
              f"{args.ball_draws} draws, batch {args.ball_batch})", flush=True)
        c_ball = frame_context(policy, o, args.ball_batch)
        M_ball = ball_flow_curvature(policy, c_ball, z[:, : args.ball_draws], args.iters, args.inner)
        del c_ball
        torch.cuda.empty_cache()
        np.savez(ball_path, M_ball=M_ball.astype(np.float32))
        print(f"  M_ball  median {np.median(M_ball):.4g}  max {M_ball.max():.4g}", flush=True)

    meta_path = args.out / "conditions.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if args.sizes_from is not None:
        if not args.apriori_direction:
            raise SystemExit("--sizes-from needs the a priori direction: the realized one reads z_prime per "
                             "condition from --full, which only holds the conditions it was run on")
        src_meta = json.loads(args.sizes_from.read_text())
        fams = set(args.families) if args.families else None
        wanted = [ray_condition(m["ray"], m["level"]) for m in src_meta.values()
                  if m.get("op") == "ray" and not m.get("control")
                  and (fams is None or m["ray"] in fams)
                  and args.min_level * (1 - 1e-9) <= m["level"] <= args.max_level]
        wanted.sort(key=lambda c: (c["ray"], c["level"]))
    else:
        wanted = SETS[args.set]
    if args.only is not None:
        wanted = [c for c in wanted if c["id"] in args.only]
    print(f"{len(wanted)} conditions", flush=True)
    for cond in wanted:
        cid = cond["id"]
        out_path = args.out / f"{cid}.npz"
        if cid in meta and out_path.exists():
            continue
        o_prime = observe_condition(policy, scene, clean, cond, None, rays)
        du = image_change(o, o_prime)

        if args.apriori_direction:                 # Delta c-hat and row 0: no perturbed model evaluation at all,
            dc_hat = context_tangent(policy, o, image_tangent(o, o_prime))     # so --full's per-condition runs are
            dc = tuple(t.expand(args.batch, *t.shape[1:]).contiguous() for t in dc_hat)          # not needed here
            delta = apriori_states(policy, c, dc_hat, z)
        else:                                      # eq. 38 as printed: the realized pair
            full_meta = json.loads((args.full / "conditions.json").read_text())
            src = args.full / f"{cid}.npz"
            if cid not in full_meta or not src.exists():
                print(f"{cid:<24} skipped: not in {args.full}", flush=True)
                continue
            zp = np.load(src)["z_prime"]
            if zp.shape[-1] != 32:
                raise SystemExit(f"{src} is {zp.shape[-1]}-channel: rerun run_flow_steps with --full-state")
            delta = torch.as_tensor(zp[:, : args.n], device=policy.device) - z
            c_prime = frame_context(policy, o_prime, args.batch)
            dc = c.change(c_prime)

        M_dir = joint_flow_curvature(policy, c, z, delta, dc)
        np.savez(out_path, M_dir=M_dir.astype(np.float32))
        meta[cid] = {**cond, "du_norm": du, "du_rel": du / o_norm,
                     # ||delta_N||, the endpoint of the displacement the direction is built from (the a priori one
                     # or the realized one). It used to record ||z'_N|| instead, which its name never meant and
                     # nothing ever read.
                     "delta_norm_N": float(delta[-1].flatten(1).double().norm(dim=1).mean())}
        meta_path.write_text(json.dumps(meta, indent=1))
        print(f"{cid:<24} ||Delta o|| {du:9.3f}  M_dir median {np.median(M_dir):.4g}  max {M_dir.max():.4g}",
              flush=True)
    scene.close()


if __name__ == "__main__":
    main()
