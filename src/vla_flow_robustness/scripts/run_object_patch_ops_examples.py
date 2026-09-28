"""Local operators on a patch at the task object, and global ones on the whole camera image, at target ||Delta c||_F:
the inputs, and the figure of them (GPU, about 4 minutes).

    MUJOCO_GL=egl python -m vla_flow_robustness.scripts.run_object_patch_ops_examples \
        --results results/pi05_libero_finetuned/spatial_t0_step20 --fig figures/pi05_libero_finetuned/spatial_t0_step20

The patch is --size x --size pixels of the --camera image on --target (by default the task's first object of
interest): with --placement object, run_object_patch_examples' block of whole tokens holding the most of the object;
with --placement edge, that block slid right (or --edge-side left) in the displayed image until it is --edge-share
object and the rest background (object_patch.edge_block; no longer on the token grid); with --placement centre,
centred on the object's pixel centroid (object_patch.centred_block; not on the token grid either). An operator
global_<op> applies <op> to the whole camera image instead of the patch. Per operator of perturbations/patch_ops
(--ops), a
ladder of batch-1 contexts over its strength (STRENGTHS, log-spaced) is inverted at each --at target (the first
crossing, context_shift.invert, on log strength) and refined by bisection on the true ||Delta c||_F inside that
ladder step (to 0.1%, at most --refine steps); a target under the ladder's first rung is bisected below it (down to
that strength / BELOW_LADDER; left out if still missed by more than 0.1%), and one past the ladder's peak is reported
and left out. Writes
<results>/context_object_patch_ops_<size>x<size>[_<placement>][_left][_<camera>]/ (the camera named unless it is
the wrist):

    patch.npz       region, mask (the object), crop_mask (what the close-up frames), crop, corner
    ladders.json    per operator, the strength, achieved ||Delta o|| and ||Delta c||_F along the ladder, and its peak
    examples.json   per reached target (<op>_dc<target>): the operator, strength, ||Delta o|| and ||Delta c||_F (fro,
                    fro_rel, op; batch-1 contexts)
    examples.npz    the displayed clean and perturbed inputs of the camera
    perturbed.npz   the perturbed camera image itself [3, 224, 224] per input, for run_example_bound

and <fig>/context_example_object_patch_ops_<size>x<size>[_<placement>][_left][_<camera>].pdf: the close-ups frame
the object and the patch with CROP_MARGIN tokens around them, zoomed in by CROP_ZOOM (--replot redraws it from the
saved run).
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
from ..perturbations.object_patch import centred_block, edge_block, object_mask, square_block
from ..perturbations.patch_direction import PATCH
from ..perturbations.patch_ops import OPS as PATCH_OPS
from ..perturbations.patch_ops import apply_patch_op
from ..plotting import perturbation_grid
from .run_clouds import display_image
from .run_object_patch_examples import camera_slot, object_crop
from .runs import start_run

STRENGTHS = {"noise": (0.01, 300.0), "blur": (0.05, 30.0), "brightness": (1e-3, 10.0), "contrast": (1e-3, 100.0),
             "saturation": (1e-3, 100.0), "warp": (1e-3, 12.0)}
OPS = (*(f"global_{op}" for op in ("brightness", "contrast")), *PATCH_OPS)
DEFAULT_OPS = ("global_brightness", "global_contrast", "noise", "blur", "saturation", "warp")
CROP_MARGIN = 2              # tokens around the object and the patch in the close-ups: the patch in its scene
CROP_ZOOM = 1.1              # and then zoomed in by this much about the same centre
BELOW_LADDER = 100           # a target under the ladder's first rung is bisected down to its strength / this


def operator(op, region):
    """(patch_ops operator, region it acts on): global_<op> is <op> on the whole image."""
    return (op[len("global_"):], np.ones_like(region)) if op.startswith("global_") else (op, region)


def open_objects(policy, frame, bodies, camera):
    """(o, slot, bodies, masks): the clean policy input, the camera's slot, the bodies (None: the task's objects of
    interest in order) and each one's pixels in that camera."""
    scene = FrameScene(StudyFrame.load(frame))
    o = policy.observe(scene.batch(scene.render()))
    interest = scene.session.handles.robo_env.obj_of_interest
    bodies = [b if b is not None else interest[i] for i, b in enumerate(bodies)]
    slot = camera_slot(o, camera)
    masks = [object_mask(policy, scene, o, b)[slot] for b in bodies]
    scene.close()
    for b, m in zip(bodies, masks, strict=True):
        if not m.any():
            raise SystemExit(f"{b} is not visible in the {camera} camera")
    return o, slot, bodies, masks


def close_up(crop_mask, region, zoom=CROP_ZOOM):
    """The close-ups' (r0, r1, c0, c1) in display coordinates: object_crop's square shrunk by `zoom` about its
    centre."""
    r0, r1, c0, c1 = object_crop(crop_mask, region, margin=CROP_MARGIN)
    side = round((r1 - r0) / zoom)
    top, left = (r0 + r1 - side) // 2, (c0 + c1 - side) // 2
    return top, top + side, left, left + side


def plot(args, images, meta, region, crop, peaks):
    name = f"context_example_{out_name(args.size, args.placement, args.camera, args.edge_side)[8:]}"
    ops = [op for op in args.ops if op in peaks]
    perturbation_grid.plot_patch_ops(images, meta, ops, list(args.at), region[:, ::-1], crop, args.fig, name,
                                     camera=args.camera, peaks=peaks)
    print(f"wrote {args.fig / name}.pdf", flush=True)


def replot(args):
    """The figure again from a saved run, with the current CROP_MARGIN."""
    out = args.results / out_name(args.size, args.placement, args.camera, args.edge_side)
    patch, saved = np.load(out / "patch.npz"), np.load(out / "examples.npz")
    ladders = json.loads((out / "ladders.json").read_text())
    peaks = {op: (lad["peak"] if "peak" in lad else max(lad["dc_fro"])) for op, lad in ladders.items()}
    crop = close_up(patch["crop_mask"], patch["region"])
    plot(args, {k: saved[k] for k in saved.files}, json.loads((out / "examples.json").read_text()), patch["region"],
         crop, peaks)


def out_name(size, placement="object", camera="wrist", edge_side="right"):
    return (f"context_object_patch_ops_{size}x{size}" + ("" if placement == "object" else f"_{placement}")
            + ("_left" if placement == "edge" and edge_side == "left" else "")
            + ("" if camera == "wrist" else f"_{camera}"))


def refine(measure, lo, hi, target, steps):
    """Bisection on log strength inside [lo, hi], whose ||Delta c||_F brackets `target`, until within 0.1%."""
    best = None
    for _ in range(steps):
        mid = float(np.sqrt(lo * hi))
        result = measure(mid)
        best = (mid, result)
        dc = result[1]["fro"]
        if abs(dc / target - 1) < 1e-3:
            break
        lo, hi = (mid, hi) if dc < target else (lo, mid)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True, help="the frame's results folder (its context_shift run)")
    ap.add_argument("--fig", type=Path, required=True)
    ap.add_argument("--ops", nargs="+", default=DEFAULT_OPS, choices=OPS)
    ap.add_argument("--target", default=None, help="the object's body name (default: the task's first of interest)")
    ap.add_argument("--camera", choices=tuple(CAMERA_NAMES), default="wrist")
    ap.add_argument("--size", type=int, default=28, help="patch side in pixels, a multiple of 14")
    ap.add_argument("--placement", choices=("object", "edge", "centre"), default="object")
    ap.add_argument("--edge-share", type=float, default=0.5, help="with --placement edge: the object's share")
    ap.add_argument("--edge-side", choices=("right", "left"), default="right",
                    help="with --placement edge: which way the patch slides off the object (displayed image)")
    ap.add_argument("--at", type=float, nargs="+", default=(100.0, 250.0, 500.0), help="target ||Delta c||_F")
    ap.add_argument("--ladder", type=int, default=60)
    ap.add_argument("--refine", type=int, default=14, help="bisection steps per target")
    ap.add_argument("--noise-seed", type=int, default=0)
    ap.add_argument("--replot", action="store_true", help="only redraw the figure from the saved run (CPU)")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    args = ap.parse_args()
    if args.replot:
        replot(args)
        return
    if args.size % PATCH:
        raise SystemExit(f"--size must be a multiple of {PATCH}")
    frame = json.loads((args.results / "context_shift" / "run.json").read_text())["frame"]
    out = args.results / out_name(args.size, args.placement, args.camera, args.edge_side)

    exact_numerics()
    policy = load_policy(args.checkpoint)
    o, slot, bodies, masks = open_objects(policy, frame, [args.target], args.camera)
    target, mask = bodies[0], masks[0]
    start_run(out, frame=frame, target=target, camera=args.camera, size=args.size, placement=args.placement,
              edge_share=args.edge_share, **({"edge_side": "left"} if args.edge_side == "left" else {}),
              noise_seed=args.noise_seed, ladder=args.ladder,
              strengths={op: STRENGTHS[operator(op, mask)[0]] for op in args.ops},
              checkpoint=args.checkpoint)
    if args.placement == "edge":
        region, corner, _ = edge_block(mask, args.size, args.edge_share, args.edge_side)
    elif args.placement == "centre":
        region, corner, _ = centred_block(mask, args.size)
    else:
        region, token = square_block(mask, args.size // PATCH)
        corner = (token[0] * PATCH, token[1] * PATCH)
    shares = ", ".join(f"{m[region].mean():.1%} {b}" for b, m in zip(bodies, masks, strict=True))
    print(f"the {args.size} x {args.size} patch at pixel {corner} (policy image) is {shares}", flush=True)
    images, perturbed, meta, ladders = {"clean": display_image(o.images[slot][0])}, {}, {}, {}
    with torch.no_grad():
        kv = layers(frame_context(policy, o, 1))

        def measure(strength, op):
            base, where = operator(op, region)
            o_prime = apply_patch_op(o, slot, where, base, float(strength), args.noise_seed)
            return o_prime, context_change(kv, layers(frame_context(policy, o_prime, 1))), image_change(o, o_prime)

        for op in args.ops:
            strengths = np.geomspace(*STRENGTHS[operator(op, region)[0]], args.ladder)
            dc, du = [], []
            for s in strengths:
                _, c, d = measure(s, op)
                dc.append(c["fro"])
                du.append(d)
            ladders[op] = {"strength": strengths.tolist(), "du_norm": du, "dc_fro": dc, "peak": max(dc)}
            print(f"{op}: ladder max ||Delta c||_F {max(dc):.1f} at strength {strengths[int(np.argmax(dc))]:.3g}",
                  flush=True)
            for t in args.at:
                cid = f"{op}_dc{t:g}"
                below = dc[0] > t          # under the ladder's first rung (e.g. global brightness at 1): bisect below
                if not below and invert(strengths, dc, t) is None:
                    print(f"  {cid}: out of reach (max {max(dc):.1f})", flush=True)
                    continue
                i = 0 if below else int(np.nonzero(np.asarray(dc) >= t)[0][0])
                lo = strengths[0] / BELOW_LADDER if below else strengths[max(i - 1, 0)]
                strength, (o_prime, c, d) = refine(lambda s, op=op: measure(s, op), float(lo), float(strengths[i]),
                                                   t, args.refine)
                if below and abs(c["fro"] / t - 1) > 1e-3:
                    print(f"  {cid}: below reach (||Delta c||_F {c['fro']:.4g} at strength {strength:.3g})", flush=True)
                    continue
                meta[cid] = {"family": op, "strength": strength, "target_dc": t, "du_norm": d, "dc_fro": c["fro"],
                             "dc_fro_rel": c["fro_rel"], "dc_op": c["op"]}
                images[cid] = display_image(o_prime.images[slot][0])
                perturbed[cid] = o_prime.images[slot][0].float().cpu().numpy()
                print(f"  {cid:<18} strength {strength:8.4g}  ||Delta o|| {d:8.4g}  ||Delta c||_F {c['fro']:8.1f}",
                      flush=True)

    crop_mask = np.logical_or.reduce(masks)
    crop = close_up(crop_mask, region)
    np.savez_compressed(out / "patch.npz", region=region, mask=mask, crop_mask=crop_mask, crop=np.array(crop),
                        corner=np.array(corner))
    (out / "ladders.json").write_text(json.dumps(ladders, indent=1))
    (out / "examples.json").write_text(json.dumps(meta, indent=1))
    np.savez_compressed(out / "examples.npz", **images)
    np.savez_compressed(out / "perturbed.npz", **perturbed)
    args.fig.mkdir(parents=True, exist_ok=True)
    plot(args, images, meta, region, crop, {op: ladders[op]["peak"] for op in args.ops})


if __name__ == "__main__":
    main()
