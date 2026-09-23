"""Is the bad context direction in the range of the backbone's Jacobian? (GPU)

    python -m vla_flow_robustness.scripts.run_reachability --out results/<model>/<frame>/reachability \
        --frame spatial_t0_step20

For each target context direction, solves the local least-squares problem

    min_{Delta o} || J_f(o) Delta o - Delta c ||_2^2,

by CGNR through the backbone (frame_analysis/reachability), and reports the share of the target that the clean
Jacobian's range explains. This is the LINEAR question -- what a small image change can reach to first order --
and it is convex, so the answer does not depend on where an optimiser happened to land.

Targets:

  self        J xi for a random unit image direction xi. In range by construction: the SOLVER CONTROL. If its
              residual does not go to zero, nothing else here means anything.
  brightness  J Delta o of the brightness ray. Also in range by construction, and a second control that uses a
              direction the experiments actually take.
  bad         the isotropy experiment's op-matched Gaussian draw 0 -- the direction whose action shift the
              direction-agnostic bound would have to cover.
  gaussian    an independent Gaussian context draw, to show the answer is about the subspace and not that draw.

Writes reachability.json (the adjoint test, and per target the explained share and the full CGNR trace).
"""

import argparse
import json
from pathlib import Path

import torch

from ..frame_analysis.apriori import context_tangent, image_tangent
from ..frame_analysis.clouds import frame_context, image_change
from ..frame_analysis.conditions import ray_condition
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..frame_analysis.inversion import bad_direction, block_norms, masked
from ..frame_analysis.observe import frame_rays, observe_condition
from ..frame_analysis.reachability import adjoint_test, cgnr, norm, operators
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from .runs import start_run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--size", type=float, default=5.0, help="the brightness size whose ||Delta c||_op the bad "
                                                            "direction is matched to (the answer is scale free)")
    ap.add_argument("--batch", type=int, default=16, help="batch the bad direction is drawn at, to reproduce "
                                                          "run_context_isotropy's generator exactly")
    ap.add_argument("--report", type=int, default=25)
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--frame", default="spatial_t0_step20")
    args = ap.parse_args()

    exact_numerics()
    args.out.mkdir(parents=True, exist_ok=True)
    start_run(args.out, iters=args.iters, size=args.size, batch=args.batch, checkpoint=args.checkpoint,
              frame=args.frame)
    policy = load_policy(args.checkpoint)
    scene = FrameScene(StudyFrame.load(args.frame))
    clean = scene.render()
    o = policy.observe(scene.batch(clean))

    c = frame_context(policy, o, args.batch)
    pad, keep = c.pad, c.pad[0].bool().view(1, 1, -1, 1)
    cond = ray_condition("brightness", args.size)
    o_p = observe_condition(policy, scene, clean, cond, None, frame_rays(policy, scene, clean))
    c_p = frame_context(policy, o_p, args.batch)
    dc_real = tuple(t[:1].contiguous() for t in c.change(c_p))
    target_op = block_norms(dc_real, pad)["op"]
    dc_bad = bad_direction(policy, c, target_op, seed=0)
    dc_alt = bad_direction(policy, c, target_op, seed=17)          # an independent draw, same construction
    del c, c_p
    torch.cuda.empty_cache()

    jv, jt = operators(policy, o, keep)
    like_in = [o.images[i] for i in o.cameras]
    adj = adjoint_test(jv, jt, like_in, dc_bad)
    print(f"adjoint test: <Jv,w> {adj['forward']:.8g}  <v,J^T w> {adj['adjoint']:.8g}  "
          f"rel gap {adj['rel_gap']:.3e}", flush=True)

    g = torch.Generator(device=policy.device).manual_seed(3)
    xi = tuple(torch.randn(t.shape, device=t.device, dtype=t.dtype, generator=g) for t in like_in)
    n_xi = sum(float((t.double() ** 2).sum()) for t in xi) ** 0.5
    xi = tuple(t / n_xi for t in xi)
    du_bright = image_tangent(o, o_p)

    targets = {"self": jv(xi),                                            # in range by construction: the control
               "brightness": masked(context_tangent(policy, o, du_bright), keep),
               "bad": masked(dc_bad, keep),
               "gaussian": masked(dc_alt, keep)}
    out = {"adjoint": adj, "target_op": target_op, "du_brightness": image_change(o, o_p),
           "size": args.size, "iters": args.iters, "targets": {}}
    for name, t in targets.items():
        print(f"\n  {name}: ||target||_F {norm(t):.6g}", flush=True)
        _, trace = cgnr(jv, jt, t, like_in, args.iters, args.report)
        last = trace[-1]
        out["targets"][name] = {"target_fro": norm(t), **block_norms(t, pad),
                                "rel_residual": last["rel"], "cos": last["cos"],
                                "explained": max(0.0, 1.0 - last["rel"] ** 2),
                                "du_norm": last["x_norm"], "trace": trace}
        e = out["targets"][name]
        print(f"  -> rel residual {e['rel_residual']:.6f}   cos {e['cos']:+.6f}   "
              f"explained {100 * e['explained']:.4f}%   ||Delta o|| {e['du_norm']:.4g}", flush=True)
        torch.cuda.empty_cache()

    (args.out / "reachability.json").write_text(json.dumps(out, indent=1))
    print(f"\n{'target':<12}{'F/op':>8}{'cos':>11}{'explained %':>13}{'rel resid':>11}{'||Do||':>11}")
    for name, e in out["targets"].items():
        print(f"{name:<12}{e['fro_over_op']:8.2f}{e['cos']:+11.6f}{100 * e['explained']:13.5f}"
              f"{e['rel_residual']:11.6f}{e['du_norm']:11.4g}")
    scene.close()


if __name__ == "__main__":
    main()
