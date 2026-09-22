"""Homogeneous gain of the clean flow's state Jacobians at a study frame (GPU, float32, about 2 min).

    python -m vla_flow_robustness.scripts.run_state_gain --out results/state_gain

An a-priori measurement: only the clean observation and the clean flow trajectory enter, never a perturbed one. For
each of --tangents random unit directions w, ||S T_{k,0} w|| is recorded per draw and Euler step k, in the
executed coordinates S, where
T_{k,0} = J^z_{k-1} ... J^z_0 are the state Jacobians of frame_analysis/state_gain. The first-order prediction
delta_hat_N is driven through these same products, so a draw whose gain grows sharply over the last Euler steps is
one the prediction will rest on.

Reuses the clean trajectory of a finished run_flow_steps (--clean) when it exists, so no sampling is repeated.
Writes gain.npz with norm [tangents, N+1, draws].
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from ..frame_analysis.clouds import frame_context
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..frame_analysis.state_gain import batched_gain, unit_tangents
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from .runs import start_run

NOISE_SEED, NOISE_DRAWS, TANGENT_SEED = 2, 1024, 11


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--clean", type=Path, default=None, help="a run_flow_steps clean.npz whose z is reused")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--tangents", type=int, default=16)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--frame", default="object_t5_step40", help="a study frame in frame_analysis/frames")
    args = ap.parse_args()

    exact_numerics()
    start_run(args.out, n=args.n, tangents=args.tangents, batch=args.batch, checkpoint=args.checkpoint,
              frame=args.frame, clean=args.clean)
    policy = load_policy(args.checkpoint)
    scene = FrameScene(StudyFrame.load(args.frame))
    o = policy.observe(scene.batch(scene.render()))
    c = frame_context(policy, o, args.batch)

    if args.clean is not None and args.clean.exists():
        stored = np.load(args.clean)["z"]
        if stored.shape[1] < args.n:
            raise SystemExit(f"{args.clean} holds {stored.shape[1]} draws, fewer than --n {args.n}")
        z = torch.as_tensor(stored[:, : args.n], device=policy.device)
    else:
        from ..frame_analysis.flow_steps import clean_trajectory
        z = clean_trajectory(policy, c, policy.noise(NOISE_DRAWS, NOISE_SEED)[: args.n])[0]

    norms = np.stack([batched_gain(policy, c, z, unit_tangents(policy, args.n, TANGENT_SEED + i))
                      for i in range(args.tangents)])
    np.savez(args.out / "gain.npz", norm=norms)
    scene.close()
    g = norms[:, -1]
    w = g.reshape(len(g), -1) ** 2
    ne = (w.sum(1) ** 2 / (w**2).sum(1))
    print(f"gain {norms.shape}  median {np.median(g):.3g}  n_eff per tangent "
          f"{np.median(ne):.0f} [{ne.min():.0f}, {ne.max():.0f}] of {g.shape[1]}", flush=True)


if __name__ == "__main__":
    main()
