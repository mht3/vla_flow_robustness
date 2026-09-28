"""A patch direction's context change and its inputs at matched ||Delta c||_F (CPU, several minutes): run_context_shift's
calibration ladder (batch-1 contexts, ||Delta c||_F along o + t v) for the random or worst patch of
run_patch_jacobian, inverted at each --at target, and the clean against the perturbed input of both cameras there.

    MUJOCO_GL=egl python -m vla_flow_robustness.scripts.run_context_patch_examples --frame spatial_t0_step20 \
        --directions results/pi05_libero_finetuned/spatial_t0_step20/patches/directions.npz \
        --fig figures/pi05_libero_finetuned/spatial_t0_step20 --at 100 200 500

A 14 x 14 patch acts on one camera only, and the clip to [-1, 1] caps how far it can move: past that the context
change stalls, and a target the ladder never reaches is reported and skipped. Writes
context_example_patch_<which>_<levels>.pdf and the ladder beside the directions (context_patch_<which>_ladder.json).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..frame_analysis.clouds import frame_context, image_change
from ..frame_analysis.context import context_change, layers
from ..frame_analysis.context_shift import invert
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..models import DEFAULT_CHECKPOINT, load_policy
from ..perturbations.camera import CAMERA_NAMES
from ..perturbations.patch_direction import apply_direction, load_directions
from ..plotting import perturbation_grid
from .run_clouds import display_image


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame", default="spatial_t0_step20")
    ap.add_argument("--directions", type=Path, required=True, help="run_patch_jacobian's directions.npz")
    ap.add_argument("--which", choices=("random", "worst"), default="random")
    ap.add_argument("--at", type=float, nargs="+", default=(100.0, 200.0, 500.0), help="target ||Delta c||_F")
    ap.add_argument("--fig", type=Path, required=True)
    ap.add_argument("--ladder", type=int, default=16, help="calibration sizes, log-spaced")
    ap.add_argument("--ladder-range", type=float, nargs=2, default=(0.5, 60.0))
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    args = ap.parse_args()
    policy = load_policy(args.checkpoint, dtype=None, device="cpu")
    scene = FrameScene(StudyFrame.load(args.frame))
    clean = scene.render()
    o = policy.observe(scene.batch(clean))
    scene.close()
    d = load_directions(args.directions)[args.which]
    family = f"patch_{args.which}"

    with torch.no_grad():
        kv = layers(frame_context(policy, o, 1))
        sizes = np.geomspace(*args.ladder_range, args.ladder)
        dc, du = [], []
        for s in sizes:
            o_prime = apply_direction(o, d, float(s))
            dc.append(context_change(kv, layers(frame_context(policy, o_prime, 1)))["fro"])
            du.append(image_change(o, o_prime))
            print(f"ladder  level {s:8.4g}  ||Delta o|| {du[-1]:8.4g}  ||Delta c||_F {dc[-1]:9.4g}", flush=True)
        ladder = {"camera": d["camera"], "level": sizes.tolist(), "du_norm": du, "dc_fro": dc}
        (args.directions.parent / f"context_patch_{args.which}_ladder.json").write_text(json.dumps(ladder, indent=1))

        images = {f"clean__{name}": display_image(o.images[slot][0]) for name, slot in zip(CAMERA_NAMES, o.cameras,
                                                                                         strict=True)}
        meta, cids = {}, []
        for target in args.at:
            level = invert(sizes, dc, target)
            if level is None:
                print(f"||Delta c||_F = {target:g} is out of reach along this patch (max {max(dc):.4g}): skipped")
                continue
            o_prime = apply_direction(o, d, float(level))
            cid = f"{family}_{target:g}"
            meta[cid] = {"family": family, "level": float(level), "target_dc": target,
                         "dc_fro": context_change(kv, layers(frame_context(policy, o_prime, 1)))["fro"],
                         "du_norm": image_change(o, o_prime)}
            for name, slot in zip(CAMERA_NAMES, o.cameras, strict=True):
                images[f"{cid}__{name}"] = display_image(o_prime.images[slot][0])
            cids.append(cid)
            print(f"{cid:<22} level {level:8.4g}  ||Delta o|| {meta[cid]['du_norm']:8.4g}  ||Delta c||_F "
                  f"{meta[cid]['dc_fro']:9.4g} (target {target:g})", flush=True)
    if cids:
        levels = "_".join(f"{meta[c]['dc_fro']:.0f}" for c in cids)
        perturbation_grid.plot_pair(images, meta, cids, args.fig, f"context_example_{family}_{levels}")


if __name__ == "__main__":
    main()
