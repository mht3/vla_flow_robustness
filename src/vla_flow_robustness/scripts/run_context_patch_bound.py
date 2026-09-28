"""A patch direction through a frame's context pipeline at matched ||Delta c||_F (GPU, a few minutes): the random or
worst 14 x 14 patch of run_patch_jacobian, measured and bounded the way the six image families are, so it reads
beside them.

    python -m vla_flow_robustness.scripts.run_context_patch_bound \
        --results results/pi05_libero_finetuned/spatial_t0_step20 \
        --directions results/pi05_libero_finetuned/spatial_t0_step20/patches/directions.npz \
        --fig figures/pi05_libero_finetuned/spatial_t0_step20 --at 100 200 460

Per --at target, as the frame's own runs do it:
  run_context_shift    the calibration ladder (batch-1 contexts) and its inversion; ||Delta c||_F at batch 32; the
                       executed chunks on the same 512 noise draws as the clean cloud; W2 and the paired RMS;
  run_context_bound    T1 on the first 128 of those draws, the context change taken at batch 32;
  run_context_tube     T3 with the tube at the frame's draft settings (4 draws, 2 ascent steps, the 5-point s grid)
                       and the clean norms of run_context_bound, so B = T1 + T3 compares with the frame's figures.
A patch acts on one camera, and the clip to [-1, 1] caps how far it moves the context: a target past the ladder's
peak is reported and skipped. Writes <results>/context_patch_<which>/{ladder.json,conditions.jsonl} and
context_example_patch_<which>_<levels>.pdf (clean against each perturbed input, both cameras, W2 and B).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..frame_analysis.apriori import apriori_states
from ..frame_analysis.clouds import frame_context, image_change, solve
from ..frame_analysis.context import context_change, layers
from ..frame_analysis.context_shift import invert
from ..frame_analysis.curvature import tube_flow_curvature
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from ..perturbations.camera import CAMERA_NAMES
from ..perturbations.patch_direction import apply_direction, load_directions
from ..plotting import perturbation_grid
from ..robustness_bound.transport import executed, transport
from .run_clouds import display_image
from .run_context_bound import first_order_rms, sample_chunks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True, help="the frame's results folder")
    ap.add_argument("--directions", type=Path, required=True, help="run_patch_jacobian's directions.npz")
    ap.add_argument("--which", choices=("random", "worst"), default="random")
    ap.add_argument("--at", type=float, nargs="+", default=(100.0, 200.0, 460.0), help="target ||Delta c||_F")
    ap.add_argument("--fig", type=Path, required=True)
    ap.add_argument("--ladder", type=int, default=22)
    ap.add_argument("--ladder-range", type=float, nargs=2, default=(0.02, 60.0))
    ap.add_argument("--tube-draws", type=int, default=4)
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    args = ap.parse_args()
    shift_run = json.loads((args.results / "context_shift" / "run.json").read_text())
    bound_run = json.loads((args.results / "context_bound" / "run.json").read_text())
    draws, batch = int(shift_run["draws"]), int(shift_run["batch"])
    t1_draws, zbatch = int(bound_run["t1_draws"]), int(bound_run["batch"])
    out = args.results / f"context_patch_{args.which}"
    out.mkdir(parents=True, exist_ok=True)

    exact_numerics()
    policy = load_policy(args.checkpoint)
    scene = FrameScene(StudyFrame.load(shift_run["frame"]))
    clean = scene.render()
    o = policy.observe(scene.batch(clean))
    scene.close()
    d = load_directions(args.directions)[args.which]
    family = f"patch_{args.which}"
    h = 1.0 / policy.N
    norms = {k: v.astype(np.float64)[..., : args.tube_draws]
             for k, v in np.load(args.results / "context_bound" / "norms.npz").items()}

    with torch.no_grad():
        # 1. the ladder at batch-1 contexts, as run_context_shift calibrates its rays
        kv1 = layers(frame_context(policy, o, 1))
        sizes = np.geomspace(*args.ladder_range, args.ladder)
        dc_ladder = [context_change(kv1, layers(frame_context(policy, apply_direction(o, d, float(s)), 1)))["fro"]
                     for s in sizes]
        (out / "ladder.json").write_text(json.dumps({"camera": d["camera"], "level": sizes.tolist(),
                                                     "dc_fro": dc_ladder}, indent=1))
        print("ladder ||Delta c||_F: " + " ".join(f"{v:.3g}" for v in dc_ladder) + f"  (max {max(dc_ladder):.4g})",
              flush=True)
        # the clean side, shared by every target: the clean cloud's noise and contexts, the T1 and tube chains
        a_clean = np.load(args.results / "context_shift" / "clouds" / "clean.npz")["a"].astype(np.float64)
        z0 = policy.noise(draws, 0)
        c = frame_context(policy, o, batch)
        kv = layers(c)
        cz = frame_context(policy, o, zbatch)
        z = sample_chunks(policy, cz, z0[:t1_draws], zbatch)
        cb = frame_context(policy, o, args.tube_draws)
        zt = z[:, : args.tube_draws]

    rows, images, meta = [], {}, {}
    for name, slot in zip(CAMERA_NAMES, o.cameras, strict=True):
        images[f"clean__{name}"] = display_image(o.images[slot][0])
    for target in args.at:
        level = invert(sizes, dc_ladder, target)
        if level is None:
            print(f"||Delta c||_F = {target:g}: out of reach along this patch (ladder max {max(dc_ladder):.4g})")
            continue
        start = time.time()
        o_prime = apply_direction(o, d, float(level))
        with torch.no_grad():
            c_prime = frame_context(policy, o_prime, batch)
            a_prime = executed(solve(policy, o_prime, z0, batch, c_prime))
            dc_fro = context_change(kv, layers(c_prime))["fro"]
            dc = tuple(t[:1].contiguous() for t in c.change(c_prime))
            del c_prime
        t = transport(a_clean, a_prime)
        t1 = first_order_rms(policy, c, dc, z)
        states = apriori_states(policy, cb, dc, zt)
        tube = tube_flow_curvature(policy, cb, cb, zt, states, dc, norms["a"], h)
        with np.errstate(over="ignore", invalid="ignore"):
            t3 = float(h / 2 * np.sqrt(np.mean(np.sum(norms["tau"] * tube["M_bar"], axis=0) ** 2)))
        cid = f"{family}_{target:g}"
        row = {"id": cid, "family": family, "target_dc": target, "level": float(level), "dc_fro": dc_fro,
               "du_norm": image_change(o, o_prime), "w2": float(t["W2"]), "paired_rms": float(t["C"]), "T1": t1,
               "T3": t3, "B": t1 + t3, "seconds": round(time.time() - start, 1)}
        rows.append(row)
        meta[cid] = {"family": family, "dc_fro": dc_fro, "du_norm": row["du_norm"], "w2": row["w2"],
                     "bound": row["B"] if np.isfinite(row["B"]) else float("inf")}
        for name, slot in zip(CAMERA_NAMES, o.cameras, strict=True):
            images[f"{cid}__{name}"] = display_image(o_prime.images[slot][0])
        print(f"{cid:<20} ||Delta c||_F {dc_fro:8.4g}  ||Delta o|| {row['du_norm']:7.4g}  W2 {row['w2']:.4g}  "
              f"T1 {t1:.4g}  T3 {t3:.4g}  B {row['B']:.4g}  ({row['seconds']} s)", flush=True)
        torch.cuda.empty_cache()
    (out / "conditions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if rows:
        levels = "_".join(f"{r['dc_fro']:.0f}" for r in rows)
        perturbation_grid.plot_pair(images, meta, [r["id"] for r in rows], args.fig,
                                    f"context_example_{family}_{levels}")


if __name__ == "__main__":
    main()
