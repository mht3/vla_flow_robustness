"""Gaussian noise on a patch of a task object at matched ||Delta c||_F: the inputs, and the figure of them (GPU,
about 2 minutes).

    MUJOCO_GL=egl python -m vla_flow_robustness.scripts.run_object_patch_examples \
        --results results/pi05_libero_finetuned/spatial_t0_step20 --fig figures/pi05_libero_finetuned/spatial_t0_step20

The patch (perturbations/object_patch) is the --size x --size pixel block of whole tokens of the --camera image holding
the most of --target, by default the task's first object of interest (the object to pick up). A ladder of batch-1
contexts along o + s u, s log-spaced over --ladder-range, is inverted at run_context_shift's grid targets --k, or at
the ||Delta c||_F values --at (the first crossing, context_shift.invert), as run_context_shift calibrates its rays; a
target past the ladder's peak, where the clip has saturated the patch, is reported and left out. Writes
<results>/context_object_patch_noise_<size>x<size>[_<camera>]/ (the camera named unless it is the wrist):

    patch.npz       region (the patch), mask (the object) [224, 224] in the policy image, crop (r0, r1, c0, c1): the
                    object's tokens and the patch with one token around them, in display coordinates
    ladder.json     the level s, achieved ||Delta o|| and ||Delta c||_F along the ladder
    examples.json   per reached target (object_patch_noise_<k>, or object_patch_noise_dc<target> with --at): the
                    level, ||Delta o||, ||Delta c||_F (fro, fro_rel, op; batch-1 contexts), std_8bit (the achieved
                    change's standard deviation on the patch, in 8-bit units) and clipped_share
    examples.npz    the displayed clean and perturbed inputs of the camera

and <fig>/context_example_object_patch_noise_<size>x<size>_<levels>.pdf.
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
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from ..perturbations.camera import CAMERA_NAMES
from ..perturbations.image_direction import apply_image_direction
from ..perturbations.object_patch import clipped_share, noise_direction, object_mask, square_block
from ..perturbations.patch_direction import PATCH
from ..plotting import perturbation_grid
from .run_clouds import display_image
from .runs import start_run

KS = (22, 23, 25, 27, 29)           # the matched grid points of the saturation example: ||Delta c||_F ~ 180 ... 1960


def out_name(size, camera="wrist"):
    return f"context_object_patch_noise_{size}x{size}" + ("" if camera == "wrist" else f"_{camera}")


def camera_slot(o, camera):
    return o.cameras[list(CAMERA_NAMES).index(camera)]


def open_frame(policy, frame, target, camera):
    """(o, slot, target, mask): the clean policy input, the camera's image slot, the object and its pixels there."""
    scene = FrameScene(StudyFrame.load(frame))
    o = policy.observe(scene.batch(scene.render()))
    if target is None:
        target = scene.session.handles.robo_env.obj_of_interest[0]
    slot = camera_slot(o, camera)
    mask = object_mask(policy, scene, o, target)[slot]
    scene.close()
    if not mask.any():
        raise SystemExit(f"{target} is not visible in the {camera} camera")
    return o, slot, target, mask


def object_crop(mask, region, margin=1):
    """(r0, r1, c0, c1) in display coordinates: the tokens at least half object and the patch's, `margin` tokens
    around them, squared."""
    grid = mask.shape[0] // PATCH
    tokens = mask.reshape(grid, PATCH, grid, PATCH).mean((1, 3)) >= 0.5
    tokens |= region.reshape(grid, PATCH, grid, PATCH).any((1, 3))
    rows, cols = np.nonzero(tokens)
    lo, hi = np.array([rows.min(), cols.min()]) - margin, np.array([rows.max(), cols.max()]) + 1 + margin
    side = min(int((hi - lo).max()), grid)
    lo = np.clip(lo - (side - (hi - lo)) // 2, 0, grid - side)
    r0, c0 = (int(v) * PATCH for v in lo)
    r1, c1 = r0 + side * PATCH, c0 + side * PATCH
    width = mask.shape[1]
    return r0, r1, width - c1, width - c0                   # the display image is the policy image mirrored left-right


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True, help="the frame's results folder (its context_shift run)")
    ap.add_argument("--fig", type=Path, required=True)
    ap.add_argument("--target", default=None, help="the object's body name (default: the task's first of interest)")
    ap.add_argument("--camera", choices=tuple(CAMERA_NAMES), default="wrist")
    ap.add_argument("--size", type=int, default=28, help="patch side in pixels, a multiple of 14")
    ap.add_argument("--k", type=int, nargs="+", default=KS, help="run_context_shift grid indices")
    ap.add_argument("--at", type=float, nargs="+", default=None, help="instead: target ||Delta c||_F values")
    ap.add_argument("--ladder", type=int, default=90)
    ap.add_argument("--ladder-range", type=float, nargs=2, default=(0.05, 300.0))
    ap.add_argument("--noise-seed", type=int, default=0)
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    args = ap.parse_args()
    if args.size % PATCH:
        raise SystemExit(f"--size must be a multiple of {PATCH}")
    shift_run = json.loads((args.results / "context_shift" / "run.json").read_text())
    grid = json.loads((args.results / "context_shift" / "targets.json").read_text())["targets"]
    wanted = ([(f"object_patch_noise_dc{t:g}", None, t) for t in args.at] if args.at is not None
              else [(f"object_patch_noise_{k:02d}", k, grid[k]) for k in args.k])
    out = args.results / out_name(args.size, args.camera)

    exact_numerics()
    policy = load_policy(args.checkpoint)
    o, slot, target, mask = open_frame(policy, shift_run["frame"], args.target, args.camera)
    start_run(out, frame=shift_run["frame"], target=target, camera=args.camera, size=args.size,
              noise_seed=args.noise_seed, ladder=args.ladder, ladder_range=list(args.ladder_range),
              checkpoint=args.checkpoint)
    region, corner = square_block(mask, args.size // PATCH)
    u = noise_direction(o, slot, region, args.noise_seed)
    print(f"{target}: {mask.sum()} pixels of the {args.camera} image; the {args.size} x {args.size} patch at token "
          f"{corner} is {mask[region].mean():.0%} object", flush=True)
    sizes = np.geomspace(*args.ladder_range, args.ladder)
    with torch.no_grad():
        kv = layers(frame_context(policy, o, 1))
        dc = [context_change(kv, layers(frame_context(policy, apply_image_direction(o, u, float(s)), 1)))["fro"]
              for s in sizes]
        du = [image_change(o, apply_image_direction(o, u, float(s))) for s in sizes]
        print(f"ladder: max ||Delta c||_F {max(dc):.1f} at level {sizes[int(np.argmax(dc))]:.3g}", flush=True)
        images, meta = {"clean": display_image(o.images[slot][0])}, {}
        for cid, k, target_dc in wanted:
            level = invert(sizes, dc, target_dc)
            if level is None:
                print(f"{cid}: ||Delta c||_F = {target_dc:.1f} is out of reach (max {max(dc):.1f})", flush=True)
                continue
            o_prime = apply_image_direction(o, u, level)
            change = (o_prime.images[slot][0] - o.images[slot][0]).double()[:, torch.as_tensor(region)]
            c = context_change(kv, layers(frame_context(policy, o_prime, 1)))
            meta[cid] = {"k": k, "target_dc": target_dc, "level": level, "du_norm": image_change(o, o_prime),
                         "dc_fro": c["fro"], "dc_fro_rel": c["fro_rel"], "dc_op": c["op"],
                         "std_8bit": float(change.std() * 127.5), "clipped_share": clipped_share(o_prime, slot, region)}
            images[cid] = display_image(o_prime.images[slot][0])
            m = meta[cid]
            print(f"{cid}  level {level:8.4g}  ||Delta o|| {m['du_norm']:8.4g}  noise std {m['std_8bit']:5.1f}/255  "
                  f"clipped {m['clipped_share']:.0%}  ||Delta c||_F {m['dc_fro']:8.1f} (target {target_dc:.1f})",
                  flush=True)

    crop = object_crop(mask, region)
    np.savez_compressed(out / "patch.npz", region=region, mask=mask, crop=np.array(crop))
    (out / "ladder.json").write_text(json.dumps({"target": target, "corner_token": list(map(int, corner)),
                                                 "object_share": float(mask[region].mean()), "level": sizes.tolist(),
                                                 "du_norm": du, "dc_fro": dc}, indent=1))
    (out / "examples.json").write_text(json.dumps(meta, indent=1))
    np.savez_compressed(out / "examples.npz", **images)
    if meta:
        args.fig.mkdir(parents=True, exist_ok=True)
        levels = "_".join(f"{m['dc_fro']:.0f}" for m in meta.values())
        name = f"context_example_{out_name(args.size, args.camera)[8:]}_{levels}"
        perturbation_grid.plot_object_patch(images, meta, list(meta), region[:, ::-1], crop, args.fig, name,
                                            camera=args.camera)
        print(f"wrote {args.fig / name}.pdf", flush=True)


if __name__ == "__main__":
    main()
