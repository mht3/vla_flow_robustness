"""Wall time and peak GPU memory of Theorem 1 against direct sampling, stage by stage, for one frame and one input
(GPU, about 10 minutes): the numbers of the computational-cost appendix.

    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MUJOCO_GL=egl \
        python -m vla_flow_robustness.scripts.run_cost_benchmark \
        --results results/pi05_libero_finetuned/spatial_t0_step20 --input global_brightness_dc250

Mirrors run_example_bound.main on the examples run's saved input. Per frame, once: the clean contexts, the clean
trajectories on 128 draws, the clean cloud on 512 draws and the clean norms ||J^z_k||_op, tau_l on the tube's draws.
Per input, direct sampling: the perturbed context, 512 perturbed draws and the exact W2; Theorem 1: Delta c, T1 on
128 draws, delta-hat_k and the tube search (curvature.fixed_tube_curvature, no perturbed flow) at each --grid
S:R (S s-points, the centre + radial pair + R random directions); the actual-direction oracle for reference (it
needs the perturbed flow). Every stage is timed between torch.cuda.synchronize() calls, with the peak memory
allocated during it. Writes <results>/cost_benchmark/<input>.json.
"""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from ..frame_analysis.apriori import apriori_states
from ..frame_analysis.clouds import frame_context, solve
from ..frame_analysis.context import context_change, layers
from ..frame_analysis.curvature import S_GRID, fixed_tube_curvature, joint_flow_curvature
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..frame_analysis.operator_norms import clean_norms
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from ..robustness_bound.transport import executed, transport
from .run_context_bound import first_order_rms, sample_chunks
from .run_example_bound import inputs
from .run_object_patch_examples import camera_slot


def numpy64(x):
    return x.detach().double().cpu().numpy() if torch.is_tensor(x) else np.asarray(x, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True, help="the frame's results folder")
    ap.add_argument("--examples", default="context_object_patch_ops_28x28_edge")
    ap.add_argument("--input", default="global_brightness_dc250", help="an input id of the examples run")
    ap.add_argument("--grid", nargs="+", default=("5:2", "7:4", "11:2"), help="tube grids S:R to time")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    args = ap.parse_args()
    folder = args.results / args.examples
    run = json.loads((folder / "run.json").read_text())
    examples = json.loads((folder / "examples.json").read_text())
    log = {}

    def timed(name, fn):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        resident = torch.cuda.memory_allocated()
        start = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        log[name] = {"seconds": time.perf_counter() - start, "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                     "resident_gib": resident / 2**30}
        print(f"{name:<62} {log[name]['seconds']:8.2f} s   peak {log[name]['peak_gib']:6.2f} GiB "
              f"(resident {log[name]['resident_gib']:5.2f})", flush=True)
        return out

    exact_numerics()
    policy = timed("model load (float32)", lambda: load_policy(args.checkpoint))
    h = 1.0 / policy.N
    frame = json.loads((args.results / "context_shift" / "run.json").read_text())["frame"]
    scene = FrameScene(StudyFrame.load(frame))
    o = policy.observe(scene.batch(scene.render()))
    scene.close()
    o_prime = inputs(folder, run, o, camera_slot(o, run["camera"]), examples)(args.input)

    with torch.no_grad():
        z0 = policy.noise(512, 0)
        c = timed("frame: clean context, batch 32", lambda: frame_context(policy, o, 32))
        cz = timed("frame: clean context, batch 16", lambda: frame_context(policy, o, 16))
        cd = timed("frame: clean context, batch 8", lambda: frame_context(policy, o, 8))
        c1 = frame_context(policy, o, 1)
        z = timed("frame: clean trajectories, 128 draws", lambda: sample_chunks(policy, cz, z0[:128], 16))
        a_clean = timed("frame: clean cloud, 512 draws", lambda: executed(solve(policy, o, z0, 32, c)))
    zt = z[:, :8]
    norms = timed("frame: clean norms ||J^z_k||, tau_l, 8 draws", lambda: clean_norms(policy, cd, zt))
    a, tau = numpy64(norms["a"]), numpy64(norms["tau"])

    with torch.no_grad():
        cp = timed("sampling: perturbed context, batch 32", lambda: frame_context(policy, o_prime, 32))
        a_prime = timed("sampling: perturbed cloud, 512 draws",
                        lambda cp=cp: executed(solve(policy, o_prime, z0, 32, cp)))
        dc_fro = context_change(layers(c), layers(cp))["fro"]
        del cp
    moved = timed("sampling: exact W2 of the two clouds (CPU)", lambda: transport(a_clean, a_prime))

    with torch.no_grad():
        def delta_c():
            return tuple(t[:1].contiguous() for t in c1.change(frame_context(policy, o_prime, 1)))
        dc = timed("theorem 1: Delta c (perturbed context, batch 1)", delta_c)
    t1 = timed("theorem 1: T1, 128 draws", lambda: first_order_rms(policy, c, dc, z))
    states = timed("theorem 1: delta-hat_k, 8 draws", lambda: apriori_states(policy, cd, dc, zt))
    tubes = {}
    for spec in args.grid:
        s_points, random_dirs = (int(v) for v in spec.split(":"))
        s_grid = tuple(float(v) for v in np.linspace(0, 1, s_points))
        tube = timed(f"theorem 1: tube search, {s_points} s x {3 + random_dirs} candidates, 8 draws",
                     lambda s_grid=s_grid, r=random_dirs: fixed_tube_curvature(policy, cz, zt, states, dc, a, h,
                                                                                s_grid=s_grid, random_dirs=r))
        t3 = float(h / 2 * np.sqrt(np.mean(np.sum(tau * numpy64(tube["M_bar"]), axis=0) ** 2)))
        tubes[spec] = {"T3": t3, "B": t1 + t3}
    with torch.no_grad():
        realized = timed("oracle: perturbed trajectories, 16 draws",
                         lambda: sample_chunks(policy, frame_context(policy, o_prime, 16), z0[:16], 16))
    timed("oracle: actual-direction curvature, 16 draws, 5 s",
          lambda: joint_flow_curvature(policy, cz, z[:, :16], realized - z[:, :16], dc, S_GRID))

    out = {"frame": frame, "input": args.input, "dc_fro": dc_fro, "w2": float(moved["W2"]),
           "paired_rms": float(moved["C"]), "T1": t1, "tubes": tubes, "stages": log,
           "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "python": platform.python_version(),
           "weights_gib": log["model load (float32)"]["peak_gib"], "checkpoint": args.checkpoint}
    path = args.results / "cost_benchmark" / f"{args.input}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(f"||Delta c||_F {dc_fro:.1f}  W2 {out['w2']:.4g}  T1 {t1:.4g}  "
          + "  ".join(f"[{k}] T3 {v['T3']:.4g} B {v['B']:.4g}" for k, v in tubes.items()) + f"; wrote {path}")


if __name__ == "__main__":
    main()
