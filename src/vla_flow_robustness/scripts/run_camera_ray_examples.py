"""The paper's image-family rays on ONE camera at target ||Delta c||_F: the inputs, and the figure of them (GPU, about
a minute per family).

    MUJOCO_GL=egl python -m vla_flow_robustness.scripts.run_camera_ray_examples \
        --results results/pi05_libero_finetuned/spatial_t0_step20 \
        --fig figures/pi05_libero_finetuned/spatial_t0_step20 --families brightness saturation zoom --at 10 100 200 500

Each family's direction is its ray (perturbations/image_direction, frame_analysis.observe.frame_rays) with the
reference operator applied to the --camera image only, u = (o_ref - o) / ||o_ref - o||, zero on the other camera: the
secant of the same operator at the same reference level, confined to one camera. A ladder of batch-1 contexts along
o + s u, s log-spaced over --ladder-range, is inverted at each --at target (the first crossing, context_shift.invert);
a target past the ladder's peak, where the clip has saturated the image, is reported and left out. Writes
<results>/context_camera_rays_<camera>/:

    directions.npz  per family, u on the camera's image slot [3, 224, 224]
    ladders.json    per family, the level s, achieved ||Delta o|| and ||Delta c||_F along the ladder
    examples.json   per reached target (<camera>_<family>_dc<target>): the family, the direction, the level,
                    ||Delta o|| and ||Delta c||_F (fro, fro_rel, op; batch-1 contexts)
    examples.npz    the displayed clean and perturbed inputs of the camera

and per family <fig>/context_example_<camera>_<family>_<levels>.pdf. run_example_bound bounds them.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..frame_analysis.clouds import frame_context, image_change
from ..frame_analysis.conditions import IMAGE_TAGS, RAY_REFERENCE
from ..frame_analysis.context import context_change, layers
from ..frame_analysis.context_shift import invert
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from ..perturbations.camera import CAMERA_NAMES
from ..perturbations.image_direction import apply_image_direction, family_direction
from ..plotting import perturbation_grid
from .run_clouds import display_image
from .run_object_patch_examples import camera_slot
from .runs import start_run


def out_name(camera):
    return f"context_camera_rays_{camera}"


def camera_rays(policy, scene, clean, o, families, camera):
    """{family: u}, each family's ray with its reference operator on `camera` only (image_direction's layout)."""
    images = next(i for i, name in IMAGE_TAGS.items() if name == camera)
    return {f: family_direction(o, policy.observe(scene.batch(scene.perturbed(clean, {**RAY_REFERENCE[f],
                                                                                       "images": images}))))
            for f in families}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True, help="the frame's results folder (its context_shift run)")
    ap.add_argument("--fig", type=Path, required=True)
    ap.add_argument("--families", nargs="+", default=("brightness", "saturation", "zoom"), choices=tuple(RAY_REFERENCE))
    ap.add_argument("--camera", choices=tuple(CAMERA_NAMES), default="wrist")
    ap.add_argument("--at", type=float, nargs="+", default=(10.0, 100.0, 200.0, 500.0), help="target ||Delta c||_F")
    ap.add_argument("--ladder", type=int, default=90)
    ap.add_argument("--ladder-range", type=float, nargs=2, default=(0.01, 500.0))
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    args = ap.parse_args()
    frame = json.loads((args.results / "context_shift" / "run.json").read_text())["frame"]
    out = args.results / out_name(args.camera)

    exact_numerics()
    start_run(out, frame=frame, camera=args.camera, ladder=args.ladder, ladder_range=list(args.ladder_range),
              checkpoint=args.checkpoint)
    policy = load_policy(args.checkpoint)
    scene = FrameScene(StudyFrame.load(frame))
    clean = scene.render()
    o = policy.observe(scene.batch(clean))
    rays = camera_rays(policy, scene, clean, o, args.families, args.camera)
    scene.close()
    slot = camera_slot(o, args.camera)
    sizes = np.geomspace(*args.ladder_range, args.ladder)
    images, meta, ladders = {f"clean__{args.camera}": display_image(o.images[slot][0])}, {}, {}
    with torch.no_grad():
        kv = layers(frame_context(policy, o, 1))
        for f, u in rays.items():
            dc = [context_change(kv, layers(frame_context(policy, apply_image_direction(o, u, float(s)), 1)))["fro"]
                  for s in sizes]
            du = [image_change(o, apply_image_direction(o, u, float(s))) for s in sizes]
            ladders[f] = {"level": sizes.tolist(), "du_norm": du, "dc_fro": dc}
            print(f"{args.camera} {f}: ladder max ||Delta c||_F {max(dc):.1f} at level "
                  f"{sizes[int(np.argmax(dc))]:.3g}", flush=True)
            cids = []
            for target in args.at:
                level = invert(sizes, dc, target)
                cid = f"{args.camera}_{f}_dc{target:g}"
                if level is None:
                    print(f"  {cid}: out of reach (max {max(dc):.1f})", flush=True)
                    continue
                o_prime = apply_image_direction(o, u, level)
                c = context_change(kv, layers(frame_context(policy, o_prime, 1)))
                meta[cid] = {"family": f, "direction": f, "target_dc": target, "level": level,
                             "du_norm": image_change(o, o_prime), "dc_fro": c["fro"], "dc_fro_rel": c["fro_rel"],
                             "dc_op": c["op"]}
                images[f"{cid}__{args.camera}"] = display_image(o_prime.images[slot][0])
                cids.append(cid)
                print(f"  {cid:<28} level {level:8.4g}  ||Delta o|| {meta[cid]['du_norm']:8.4g}  ||Delta c||_F "
                      f"{c['fro']:8.1f}", flush=True)
            if cids:
                args.fig.mkdir(parents=True, exist_ok=True)
                name = f"context_example_{args.camera}_{f}_" + "_".join(f"{meta[c]['dc_fro']:.0f}" for c in cids)
                perturbation_grid.plot_pair(images, meta, cids, args.fig, name, cameras=(args.camera,))
                print(f"  wrote {args.fig / name}.pdf", flush=True)
    np.savez_compressed(out / "directions.npz", **{f: u[slot][0].float().cpu().numpy() for f, u in rays.items()})
    (out / "ladders.json").write_text(json.dumps(ladders, indent=1))
    (out / "examples.json").write_text(json.dumps(meta, indent=1))
    np.savez_compressed(out / "examples.npz", **images)


if __name__ == "__main__":
    main()
