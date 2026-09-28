"""How much Theorem 1 moves with the tube search's effort and with the numerical precision, on a frame's saved inputs
(GPU, about 4 minutes per input at the default grids).

    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MUJOCO_GL=egl \
        python -m vla_flow_robustness.scripts.run_tube_sensitivity \
        --results results/pi05_libero_finetuned/spatial_t0_step20 --inputs global_brightness_dc500 blur_dc500

Per input of the examples run (run_example_bound's inputs, draws and contexts): T1 on 128 draws and, at every
--grid S:R (S s-points; the centre, the radial pair and R fixed random directions), T3 and B = T1 + T3 on the tube's 8
draws, with the clean norms ||J^z_k||_op, tau_l of run_context_bound's norms.npz. --dtype bfloat16 loads the policy in
the checkpoint's own precision instead of float32 (the norms stay the float32 run's, so the flow's derivatives are
what changes). Writes <results>/tube_sensitivity/<dtype>.json.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..frame_analysis.apriori import apriori_states
from ..frame_analysis.clouds import frame_context
from ..frame_analysis.curvature import fixed_tube_curvature
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from .run_context_bound import first_order_rms, sample_chunks
from .run_example_bound import inputs
from .run_object_patch_examples import camera_slot


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True, help="the frame's results folder")
    ap.add_argument("--examples", default="context_object_patch_ops_28x28_edge")
    ap.add_argument("--inputs", nargs="+", required=True, help="input ids of the examples run")
    ap.add_argument("--grid", nargs="+", default=("5:0", "5:2", "5:8", "11:2"), help="tube grids S:R")
    ap.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    args = ap.parse_args()
    folder = args.results / args.examples
    run = json.loads((folder / "run.json").read_text())
    examples = json.loads((folder / "examples.json").read_text())
    norms = np.load(args.results / "context_bound" / "norms.npz")
    a, tau = (norms[key].astype(np.float64)[:, :8] for key in ("a", "tau"))

    exact_numerics()
    policy = load_policy(args.checkpoint, dtype="float32" if args.dtype == "float32" else None)
    h = 1.0 / policy.N
    frame = json.loads((args.results / "context_shift" / "run.json").read_text())["frame"]
    scene = FrameScene(StudyFrame.load(frame))
    o = policy.observe(scene.batch(scene.render()))
    scene.close()
    build = inputs(folder, run, o, camera_slot(o, run["camera"]), examples)
    with torch.no_grad():
        z0 = policy.noise(128, 0)
        c, cz, cd, c1 = (frame_context(policy, o, b) for b in (32, 16, 8, 1))
        z = sample_chunks(policy, cz, z0, 16)
    zt = z[:, :8]
    out = {"dtype": args.dtype, "frame": frame, "inputs": {}}
    for cid in args.inputs:
        with torch.no_grad():
            dc = tuple(t[:1].contiguous() for t in c1.change(frame_context(policy, build(cid), 1)))
        t1 = first_order_rms(policy, c, dc, z)
        states = apriori_states(policy, cd, dc, zt)
        row = {"T1": t1, "grids": {}}
        for spec in args.grid:
            s_points, random_dirs = (int(v) for v in spec.split(":"))
            start = time.perf_counter()
            tube = fixed_tube_curvature(policy, cz, zt, states, dc, a, h,
                                        s_grid=tuple(float(v) for v in np.linspace(0, 1, s_points)),
                                        random_dirs=random_dirs)
            with np.errstate(over="ignore", invalid="ignore"):
                t3 = float(h / 2 * np.sqrt(np.mean(np.sum(tau * tube["M_bar"], axis=0) ** 2)))
            row["grids"][spec] = {"T3": t3, "B": t1 + t3, "seconds": time.perf_counter() - start}
            print(f"{args.dtype} {cid:<24} [{spec:>4}] T1 {t1:.5g}  T3 {t3:.5g}  B {t1 + t3:.5g}  "
                  f"({row['grids'][spec]['seconds']:.0f} s)", flush=True)
        out["inputs"][cid] = row
        torch.cuda.empty_cache()
    path = args.results / "tube_sensitivity" / f"{args.dtype}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
