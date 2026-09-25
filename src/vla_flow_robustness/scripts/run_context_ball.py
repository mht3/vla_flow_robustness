"""The worst-case (ball) flow curvature on the context runs' own clean draws (GPU, about 15-20 min).

    python -m vla_flow_robustness.scripts.run_context_ball \
        --out results/pi05_libero_finetuned/spatial_t0_step20/context_ball \
        --bound results/pi05_libero_finetuned/spatial_t0_step20/context_bound

curvature.ball_flow_curvature, sup over all unit joint directions (delta_k and Delta c) of ||grad^2 u[v, v]|| at the
clean states, on the first --draws draws of run_context_bound's z_0 (seed 0) -- the same states as the predicted run
and run_context_worst_delta -- so the two worst cases in context_bound_worst_case_direction_curvature rest on the
same draws. (direction_gap/ball.npz is on run_flow_steps' seed-2 draws, at 5 outer iterations; by polarization the
ball must dominate the state block ||H_zz||_op and ||H_zc[., Delta c-hat]||_op on the same states, which it failed to
at two steps.) A power method from below: a lower estimate of the worst case. Writes ball.npz (M_ball [N, draws]).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..frame_analysis.clouds import frame_context
from ..frame_analysis.curvature import ball_flow_curvature
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..models import exact_numerics, load_policy
from .run_context_bound import sample_chunks, savez_atomic
from .runs import start_run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bound", type=Path, required=True, help="run_context_bound's folder: its z_0 and batch")
    ap.add_argument("--draws", type=int, default=16)
    ap.add_argument("--ball-batch", type=int, default=4, help="forward-over-reverse holds several copies of the cache")
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--inner", type=int, default=4)
    args = ap.parse_args()
    run = json.loads((args.bound / "run.json").read_text())
    batch = int(run["batch"])
    matched_draws = int(json.loads((Path(run["matched"]) / "run.json").read_text())["draws"])
    exact_numerics()
    start_run(args.out, bound=str(args.bound.resolve()), draws=args.draws, ball_batch=args.ball_batch,
              iters=args.iters, inner=args.inner, checkpoint=run["checkpoint"], frame=run["frame"])
    if (args.out / "ball.npz").exists():
        return
    policy = load_policy(run["checkpoint"])
    scene = FrameScene(StudyFrame.load(run["frame"]))
    o = policy.observe(scene.batch(scene.render()))
    scene.close()
    z = sample_chunks(policy, frame_context(policy, o, batch), policy.noise(matched_draws, 0)[: args.draws], batch)
    start = time.time()
    M = ball_flow_curvature(policy, frame_context(policy, o, args.ball_batch), z, args.iters, args.inner)
    savez_atomic(args.out / "ball.npz", M_ball=M.astype(np.float64))
    print(f"ball on {args.draws} draws ({time.time() - start:.0f} s): per-step median "
          f"{np.round(np.median(M, 1), 4).tolist()}", flush=True)


if __name__ == "__main__":
    main()
