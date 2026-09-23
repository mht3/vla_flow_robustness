"""What each size ||Delta o|| looks like: the policy's input image along every common-scale direction at a few coarse
sizes, for the appendix figure perturbation_examples (CPU, about a minute; only the preprocessor runs).

    python -m vla_flow_robustness.scripts.run_input_examples --out results/input_examples \
        --directions results/patches/directions.npz

Writes examples.npz with the clean and perturbed images of both cameras, upright uint8 [224, 224, 3], keyed
"<condition>__<camera>", and examples.json with the achieved ||Delta o|| of each (the clip to [-1, 1] can shorten a
step), the camera it changes most, the patch location of the patch directions, and for a direction its reference
condition (level and ||Delta o||), from which the figure reads the physical level the size stands for.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ..frame_analysis.clouds import image_change
from ..frame_analysis.conditions import RAY_REFERENCE, direction_condition, ray_condition
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..frame_analysis.observe import frame_rays, observe_condition
from ..models import DEFAULT_CHECKPOINT, load_policy
from ..perturbations.camera import CAMERA_NAMES
from ..perturbations.patch_direction import PATCH, load_directions
from .run_clouds import display_image
from .runs import start_run

RAY_SIZES = (0.1, 1.0, 5.0, 20.0, 50.0, 100.0)
PATCH_SIZES = (0.1, 1.0, 2.0, 5.0, 20.0)     # a patch direction clips beyond ||Delta o|| ~ 5-15
RAY_FAMILIES = ("brightness", "noise", "contrast", "zoom", "gaussian_blur", "saturation", "hue", "wrist_yaw")
EXAMPLES = ([ray_condition(f, s) for f in RAY_FAMILIES for s in RAY_SIZES]
            + [direction_condition(w, s) for w in ("worst", "random") for s in PATCH_SIZES])


def changed_slot(o, o_prime):
    """The camera slot the perturbation changes most: the one a figure row shows."""
    return max(o.cameras, key=lambda s: float((o_prime.images[s] - o.images[s]).abs().sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--directions", type=Path, default=Path("results/patches/directions.npz"))
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--frame", default="object_t5_step40", help="a study frame in frame_analysis/frames")
    ap.add_argument("--sizes", default=None, help="comma list of ||Delta o|| instead of RAY_SIZES")
    ap.add_argument("--families", default=None, help="comma list of ray families instead of RAY_FAMILIES")
    ap.add_argument("--no-patches", action="store_true", help="rays only, no patch directions")
    args = ap.parse_args()

    sizes = tuple(float(v) for v in args.sizes.split(",")) if args.sizes else RAY_SIZES
    families = tuple(args.families.split(",")) if args.families else RAY_FAMILIES
    examples = [ray_condition(f, s) for f in families for s in sizes]
    if not args.no_patches:
        examples += [direction_condition(w, s) for w in ("worst", "random") for s in PATCH_SIZES]

    start_run(args.out, checkpoint=args.checkpoint, frame=args.frame)
    policy = load_policy(args.checkpoint, dtype=None, device="cpu")       # the preprocessor is all that runs
    scene = FrameScene(StudyFrame.load(args.frame))
    clean = scene.render()
    o = policy.observe(scene.batch(clean))
    rays = frame_rays(policy, scene, clean)
    directions = None if args.no_patches else load_directions(args.directions)
    reference = {f"ray_{f}": {"level": ref["level"], "du_norm": image_change(o, policy.observe(scene.batch(
        scene.perturbed(clean, ref))))} for f, ref in RAY_REFERENCE.items()}
    images, meta = {}, {}
    for cond in examples:
        o_prime = observe_condition(policy, scene, clean, cond, directions, rays)
        for name, slot in zip(CAMERA_NAMES, o.cameras, strict=True):
            images[f"{cond['id']}__{name}"] = display_image(o_prime.images[slot][0])
            images.setdefault(f"clean__{name}", display_image(o.images[slot][0]))
        cam = list(CAMERA_NAMES)[o.cameras.index(changed_slot(o, o_prime))]
        meta[cond["id"]] = {"family": cond["family"], "level": cond["level"], "du_norm": image_change(o, o_prime),
                            "camera": cam}
        if cond["op"] == "ray":
            meta[cond["id"]]["reference"] = reference[cond["family"]]
        if cond["op"] == "direction":
            d = directions[cond["direction"]]
            meta[cond["id"]]["patch"] = {"row": d["row"], "col": d["col"], "size": PATCH}
        print(f"{cond['id']:<24} {cam:<10} ||Delta o|| {meta[cond['id']]['du_norm']:8.3f}", flush=True)
    scene.close()
    np.savez_compressed(args.out / "examples.npz", **images)
    (args.out / "examples.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
