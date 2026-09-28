"""What a matched context change looks like: the policy's input images of each family at a few matched ||Delta c||_F
(CPU, about a minute; only the preprocessor runs), for the figure context_examples.

    python -m vla_flow_robustness.scripts.run_context_examples \
        --matched results/pi05_libero_finetuned/spatial_t0_step20/context_shift \
        --fig figures/pi05_libero_finetuned/spatial_t0_step20

For each grid index k of --k the image is run_context_shift's own condition cs_<family>_<k>: the same ray and level,
so each image is exactly the input behind that point of every context figure (its measured ||Delta c||_F is read from
the run). The defaults k = 27 and 29 are the matched ||Delta c||_F = 992 and 1961, the top of the range. Writes
context_examples_{agentview,wrist}.{pdf,png} and, beside the run, context_examples.{npz,json}.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ..frame_analysis.clouds import image_change
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..frame_analysis.observe import frame_rays
from ..models import DEFAULT_CHECKPOINT, load_policy
from ..perturbations.camera import CAMERA_NAMES
from ..perturbations.image_direction import apply_image_direction
from ..plotting import perturbation_grid
from .run_clouds import display_image

FAMILIES = ("brightness", "noise", "contrast", "zoom", "gaussian_blur", "saturation")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matched", type=Path, required=True, help="the run_context_shift folder")
    ap.add_argument("--fig", type=Path, required=True)
    ap.add_argument("--k", type=int, nargs="+", default=(27, 29), help="matched grid indices, one row each")
    ap.add_argument("--pair", nargs="+", metavar="FAMILY K", default=None,
                    help="instead: a family at grid indices K ... up close, clean against each perturbed input for "
                         "both cameras (context_example_<family>_<||Delta c||_F>_....pdf)")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    args = ap.parse_args()
    run = json.loads((args.matched / "run.json").read_text())
    plan = {p["id"]: p for p in json.loads((args.matched / "targets.json").read_text())["plan"]}
    measured = {json.loads(line)["id"]: json.loads(line) for line in
                (args.matched / "conditions.jsonl").read_text().splitlines()}

    policy = load_policy(args.checkpoint, dtype=None, device="cpu")       # the preprocessor is all that runs
    scene = FrameScene(StudyFrame.load(run["frame"]))
    clean = scene.render()
    o = policy.observe(scene.batch(clean))
    rays = frame_rays(policy, scene, clean)
    scene.close()
    images, meta = {}, {}
    for name, slot in zip(CAMERA_NAMES, o.cameras, strict=True):
        images[f"clean__{name}"] = display_image(o.images[slot][0])
    wanted = [(args.pair[0], int(k)) for k in args.pair[1:]] if args.pair else [(f, k) for k in args.k for f in FAMILIES]
    for f, k in wanted:
        cid = f"cs_{f}_{k:02d}"
        o_prime = apply_image_direction(o, rays[f], plan[cid]["level"])
        for name, slot in zip(CAMERA_NAMES, o.cameras, strict=True):
            images[f"{cid}__{name}"] = display_image(o_prime.images[slot][0])
        meta[cid] = {"family": f, "k": k, "level": plan[cid]["level"], "target_dc": plan[cid]["target_dc"],
                     "dc_fro": measured[cid]["dc_fro"], "du_norm": image_change(o, o_prime),
                     "du_norm_matched": measured[cid]["du_norm"]}
        print(f"{cid:<22} ||Delta c||_F {meta[cid]['dc_fro']:8.4g}  ||Delta o|| {meta[cid]['du_norm']:8.4g} "
              f"(matched run {meta[cid]['du_norm_matched']:8.4g})", flush=True)
    if args.pair:
        cids = [f"cs_{f}_{k:02d}" for f, k in wanted]
        # each point's measured W2 (run_context_shift, 512 draws) and Theorem 1's bound B = T1 + T3 (the tube)
        from .make_context_bound import TUBE_RUN, rows_of, use_predicted_curvature
        folder = args.matched.parent
        bounds = {r["id"]: r for r in use_predicted_curvature(rows_of(folder)[0], folder, TUBE_RUN)}
        for c in cids:
            r = bounds.get(c)
            meta[c]["w2"] = measured[c]["w2"]
            meta[c]["bound"] = None if r is None else float("inf") if r.get("diverged_known") else r.get("B_known")
            print(f"{c:<22} measured W2 {meta[c]['w2']:.4g}  Theorem 1 {meta[c]['bound']}", flush=True)
        args.fig.mkdir(parents=True, exist_ok=True)
        levels = "_".join(f"{meta[c]['dc_fro']:.0f}" for c in cids)
        perturbation_grid.plot_pair(images, meta, cids, args.fig, f"context_example_{args.pair[0]}_{levels}")
        return
    np.savez_compressed(args.matched / "context_examples.npz", **images)
    (args.matched / "context_examples.json").write_text(json.dumps(meta, indent=1))
    args.fig.mkdir(parents=True, exist_ok=True)
    for camera in CAMERA_NAMES:
        perturbation_grid.plot_context(images, meta, args.fig, camera, families=FAMILIES, ks=tuple(args.k))


if __name__ == "__main__":
    main()
