"""Why a direction-agnostic bound is hopeless: equal-magnitude context changes, wildly unequal action shifts (GPU).

    python -m vla_flow_robustness.scripts.run_context_isotropy --out results/<model>/<frame>/context_isotropy \
        --frame spatial_t0_step20

For each size ||Delta o||, this builds two families of action clouds from the SAME shared noise:

  (a) the real one.  o' = o + Delta o along the brightness ray, c' = VLM(o'), cloud under c'. One direction, the
      one the perturbation actually produces.
  (b) the isotropic one.  c + w for Gaussian w on the valid prefix tokens, RESCALED so that ||w|| matches ||Delta c||
      -- once in the operator norm, once in the Frobenius norm, because the two disagree by ~6x on a Gaussian and
      the choice is exactly the convention the theory has to fix.

If the action shift under (b) is far larger than under (a) at equal magnitude, then no constant that depends on
||Delta c|| alone can be both valid and useful: it has to cover (b) while the perturbation only ever does (a).
That is the empirical case for the directional formulation, and it is independent of any curvature estimate.

Writes clouds.npz (clean, real and isotropic action clouds, executed chunk) and clouds.json (the norms).
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from ..frame_analysis.clouds import frame_context, image_change, solve
from ..frame_analysis.conditions import ray_condition
from ..frame_analysis.context import context_change, layers
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..frame_analysis.observe import frame_rays, observe_condition
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from .run_flow_steps import NOISE_DRAWS, NOISE_SEED
from .runs import start_run


def gaussian_context(c, gen, keep):
    """A Gaussian tangent on the VALID prefix tokens, in Context.tensors layout (padding left at zero)."""
    return tuple(torch.randn(t.shape, device=t.device, dtype=t.dtype, generator=gen) * keep for t in c.tensors)


def scaled_to(c, w, target, norm):
    """`w` rescaled so that its `norm` ("op" or "fro") equals `target`, and the achieved norms."""
    base = context_change(layers(c), layers(c.with_tensors(tuple(a + b for a, b in zip(c.tensors, w, strict=True)))))
    scale = target / base[norm]
    out = tuple(scale * t for t in w)
    got = context_change(layers(c), layers(c.with_tensors(tuple(a + b for a, b in zip(c.tensors, out, strict=True)))))
    return out, got


def image_gaussian(policy, scene, clean, o, gen):
    """A Gaussian perturbation of the CAMERA IMAGES, unit ||Delta o||, as an observation."""
    raw = tuple(torch.randn(o.images[i].shape, device=o.images[i].device, dtype=o.images[i].dtype, generator=gen)
                for i in o.cameras)
    n = torch.sqrt(sum((t.double() ** 2).sum() for t in raw))
    unit = [(t / n).to(t.dtype) for t in raw]

    def at(scale):
        slots = list(o.images)
        for i, du in zip(o.cameras, unit, strict=True):
            slots[i] = (o.images[i] + scale * du).clamp(-1.0, 1.0)     # stay a valid image
        return replace(o, images=tuple(slots))

    return at


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sizes", type=float, nargs="*", default=[100.0, 0.1])
    ap.add_argument("--draws", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--random", type=int, default=5, help="isotropic directions per size and per norm")
    ap.add_argument("--image-gaussian", type=int, default=5,
                    help="Gaussian perturbations of the IMAGE, rescaled so the induced ||Delta c||_op matches the "
                         "real one. Unlike a context-space Gaussian these are physically realisable, so they say "
                         "whether the backbone can even PRODUCE a spread-out context change.")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--frame", default="spatial_t0_step20")
    args = ap.parse_args()

    exact_numerics()
    args.out.mkdir(parents=True, exist_ok=True)
    start_run(args.out, draws=args.draws, batch=args.batch, checkpoint=args.checkpoint, frame=args.frame,
              random=args.random)
    policy = load_policy(args.checkpoint)
    scene = FrameScene(StudyFrame.load(args.frame))
    clean = scene.render()
    o = policy.observe(scene.batch(clean))
    c = frame_context(policy, o, args.batch)
    c_layers = layers(c)
    rays = frame_rays(policy, scene, clean)
    keep = c.pad[0].bool().view(1, 1, -1, 1)
    gen = torch.Generator(device=policy.device).manual_seed(0)

    z0 = policy.noise(NOISE_DRAWS, NOISE_SEED)[: args.draws]
    out = {"clean": solve(policy, o, z0, args.batch, c)}
    meta = {}
    print(f"clean cloud: {out['clean'].shape}\n")

    for size in args.sizes:
        tag = f"{size:g}"
        cond = ray_condition("brightness", size)
        o_p = observe_condition(policy, scene, clean, cond, None, rays)
        du = image_change(o, o_p)
        c_p = frame_context(policy, o_p, args.batch)
        dc = context_change(c_layers, layers(c_p))
        out[f"real_{tag}"] = solve(policy, o_p, z0, args.batch, c_p)
        meta[tag] = {"du_norm": du, "dc_fro": dc["fro"], "dc_op": dc["op"], "dc_fro_rel": dc["fro_rel"],
                     "fro_over_op": dc["fro"] / dc["op"], "isotropic": {}}
        print(f"||Delta o|| {du:8.3f}   ||Delta c||_F {dc['fro']:10.4g}   ||Delta c||_op {dc['op']:10.4g}"
              f"   F/op {dc['fro'] / dc['op']:.2f}", flush=True)

        for norm in ("op", "fro"):
            got = []
            for i in range(args.random):
                w, achieved = scaled_to(c, gaussian_context(c, gen, keep), dc[norm], norm)
                c_w = c.with_tensors(tuple(a + b for a, b in zip(c.tensors, w, strict=True)))
                out[f"iso_{norm}_{tag}_{i}"] = solve(policy, o, z0, args.batch, c_w)
                got.append({"fro": achieved["fro"], "op": achieved["op"]})
                del c_w, w
                torch.cuda.empty_cache()
            meta[tag]["isotropic"][norm] = got
            print(f"   isotropic matched on {norm:<3}: ||w||_F {got[0]['fro']:10.4g}  ||w||_op {got[0]['op']:10.4g}"
                  f"   ({args.random} directions)", flush=True)

        img = []
        for i in range(args.image_gaussian):     # a Gaussian IMAGE change, rescaled to match ||Delta c||_op
            at = image_gaussian(policy, scene, clean, o, gen)
            probe = frame_context(policy, at(1.0), args.batch)
            one = context_change(c_layers, layers(probe))
            del probe
            torch.cuda.empty_cache()
            o_g = at(dc["op"] / one["op"])       # Delta c is near-linear in Delta o here: one secant step
            c_g = frame_context(policy, o_g, args.batch)
            got = context_change(c_layers, layers(c_g))
            out[f"img_{tag}_{i}"] = solve(policy, o_g, z0, args.batch, c_g)
            img.append({"du_norm": image_change(o, o_g), "fro": got["fro"], "op": got["op"],
                        "fro_over_op": got["fro"] / got["op"]})
            del c_g
            torch.cuda.empty_cache()
        meta[tag]["image_gaussian"] = img
        if img:
            print(f"   image Gaussian matched on op : ||Delta o|| {img[0]['du_norm']:8.3f}  "
                  f"||Delta c||_F {img[0]['fro']:10.4g}  ||Delta c||_op {img[0]['op']:10.4g}"
                  f"   F/op {img[0]['fro_over_op']:.2f}", flush=True)

    np.savez_compressed(args.out / "clouds.npz", **out)
    (args.out / "clouds.json").write_text(json.dumps(meta, indent=1))
    scene.close()


if __name__ == "__main__":
    main()
