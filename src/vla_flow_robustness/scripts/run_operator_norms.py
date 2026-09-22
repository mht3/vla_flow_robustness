"""Operator norms of the clean flow at a study frame, for the nonlinear slack of the bound (GPU, float32, ~10 min).

    python -m vla_flow_robustness.scripts.run_operator_norms --out results/operator_norms \
        --clean results/flow_steps/clean.npz

A-priori: only the clean observation and the clean trajectory of a finished run_flow_steps enter, and the result does
not depend on any perturbation, so it is computed once per frame. Writes norms.npz with a, b, tau [N, n] and
sigma [n] of frame_analysis/operator_norms for the first --n draws;
with --per-step, step_norms.npz with tau [N, N, n] and sigma [N, n] of the theorem at every flow step instead. The slack is an expectation over draws that is
estimated on these --n, fewer than the 512 of the first-order term, because each costs ~100 model evaluations.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from ..frame_analysis.clouds import frame_context
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..frame_analysis.operator_norms import clean_norms, exact_norms, step_norms
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from .runs import start_run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--clean", type=Path, required=True, help="clean.npz of a finished run_flow_steps")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--per-step", action="store_true", help="the norms of the bound at every flow step k")
    ap.add_argument("--exact", action="store_true",
                    help="tau and sigma (endpoint and per step) exactly, by the SVD of their 70-row Gram matrices")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--frame", default="object_t5_step40", help="a study frame in frame_analysis/frames")
    args = ap.parse_args()
    if args.n % args.batch:
        raise SystemExit("--n must be a multiple of --batch")

    exact_numerics()
    start_run(args.out, n=args.n, batch=args.batch, iters=args.iters, checkpoint=args.checkpoint, frame=args.frame,
              clean=args.clean)
    policy = load_policy(args.checkpoint)
    scene = FrameScene(StudyFrame.load(args.frame))
    o = policy.observe(scene.batch(scene.render()))
    c = frame_context(policy, o, args.batch)
    scene.close()
    z = torch.as_tensor(np.load(args.clean)["z"][:, : args.n], device=policy.device)
    if args.exact:                              # the batch holds the 70 executed coordinates, one draw at a time
        del c
        c70 = frame_context(policy, o, 70)
        parts = []
        for s in range(args.n):
            parts.append(exact_norms(policy, c70, z[:, s:s + 1]))
            print(f"draw {s + 1}/{args.n}  tau max {parts[-1]['tau'].max():.3g}  sigma {parts[-1]['sigma'][0]:.3g}",
                  flush=True)
        np.savez(args.out / "exact_norms.npz", **{k: np.concatenate([p[k] for p in parts], -1) for k in parts[0]})
        return
    parts = []
    for s in range(0, args.n, args.batch):
        parts.append((step_norms if args.per_step else clean_norms)(policy, c, z[:, s:s + args.batch], args.iters))
        print(f"draws {s + args.batch}/{args.n}  tau max {parts[-1]['tau'].max():.3g}  sigma "
              f"{parts[-1]['sigma'].mean():.3g}", flush=True)
    np.savez(args.out / ("step_norms.npz" if args.per_step else "norms.npz"),
             **{k: np.concatenate([p[k] for p in parts], -1) for k in parts[0]})


if __name__ == "__main__":
    main()
