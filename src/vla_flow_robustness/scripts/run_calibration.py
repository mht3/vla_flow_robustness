"""Clean calibration draws for the region A = {a : ||a - a_bar|| <= R} (GPU, float32, about 2 min).

    python -m vla_flow_robustness.scripts.run_calibration --out results/calibration

--draws clean draws from noise seed 3, a stream no paired run uses. robustness_bound/region.clean_region takes a_bar
from the first half and R from the second. Writes clean.npz with z, the final flow states z_N [draws, 50, 7].
"""

import argparse
from pathlib import Path

import numpy as np

from ..frame_analysis.clouds import solve
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from .runs import start_run

NOISE_SEED = 3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--frame", default="object_t5_step40", help="a study frame in frame_analysis/frames")
    args = ap.parse_args()

    exact_numerics()
    start_run(args.out, draws=args.draws, batch=args.batch, checkpoint=args.checkpoint, frame=args.frame)
    policy = load_policy(args.checkpoint)
    scene = FrameScene(StudyFrame.load(args.frame))
    o = policy.observe(scene.batch(scene.render()))
    scene.close()
    np.savez(args.out / "clean.npz", z=solve(policy, o, policy.noise(args.draws, NOISE_SEED), args.batch))


if __name__ == "__main__":
    main()
