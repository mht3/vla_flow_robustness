"""The composite-map bound: one directional curvature constant for the WHOLE map o -> executed chunk (GPU).

    python -m vla_flow_robustness.scripts.run_composite \
        --out results/<model>/<frame>/composite \
        --clean results/<model>/<frame>/flow_steps/clean.npz --frame spatial_t0_step20

Theorem 1 splits Delta o -> Delta c -> delta_N and pays for the split twice: eq. 41's second term charges the
VLM remainder e_c the worst-case context gain sigma (a 1400x-4100x loss on spatial_t0_step20), and eq. 40's
envelope then carries rho_c ~ ||Delta c|| (up to ~1000) inside a quadratic recursion. frame_analysis/composite
removes both by never forming Delta c: at fixed flow noise z_0 the pipeline is one smooth map
G(o) = S z_N(VLM(o)) and

    W2 <= (E ||J_G Delta o||^2)^(1/2) + (1/2) M_G(v_o) ||Delta o||^2,

whose first term is exactly the bound's existing first-order term and whose constant is directional along the
KNOWN image direction v_o. Along a ray the segment is a line, so the probe

    F(r) = J_G(o + r u) u

on a grid of r gives the curvature (the slope of F) AND the exact remainder (the integral of F - F(0)) for every
size at once. This script writes those probes; the arithmetic is CPU and lives in frame_analysis/composite.

Writes probes.npz (per family: radii, achieved ||Delta o||, G and F on the grid), terms.json (the bound's terms
at every requested size) and vlm_third.json (the third-derivative constant M3_VLM of the backbone, which is what
the ALTERNATIVE fix -- keeping the Delta c split and adding a third-order term to the directional T2 -- needs).

The grid probes the model at o + r u for r on the segment, exactly as eq. 42's remainder integral is taken over
the segment and exactly as frame_analysis/curvature already probes at o +- eps u. The probes at r = theta do
evaluate the backbone at the perturbed observation, so the segment-max constant has the same a-posteriori status
as the M_flow of run_direction_gap that the shipped headline B already uses; M_G^0, read at r = 0 from a
symmetric +-eps pair, does not and is a priori.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..frame_analysis.clouds import image_norm
from ..frame_analysis.composite import composite_terms, curvature_ladder, ray_probes
from ..frame_analysis.conditions import GAP_SIZES, MAIN_SCALE_FAMILIES
from ..frame_analysis.curvature import vlm_curvature
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..frame_analysis.observe import frame_rays
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from .runs import start_run

# Signed arclengths along the ray. The negative twins of the small radii give the central difference at r = 0
# (M_G^0 and its ladder); the positive grid covers every size the figures draw, with the 1-2-5 spacing the rest
# of the repo uses so that a segment max over it is comparable to run_direction_gap's five-point s grid.
NEGATIVE = (-0.1, -0.05, -0.02, -0.01, -0.005, -0.002, -0.001)
POSITIVE = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0, 5.0, 7.0,
            10.0, 14.0, 20.0, 30.0, 50.0, 70.0, 100.0)
RADII = (*NEGATIVE, 0.0, *POSITIVE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--clean", type=Path, required=True, help="clean.npz of a finished run_flow_steps (its z_0)")
    ap.add_argument("--n", type=int, default=16, help="draws, a multiple of --batch")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--families", nargs="*", default=list(MAIN_SCALE_FAMILIES))
    ap.add_argument("--sizes", nargs="*", type=float, default=list(GAP_SIZES),
                    help="the ||Delta o|| the bound's terms are reported at")
    ap.add_argument("--radii", nargs="*", type=float, default=list(RADII))
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--frame", default="spatial_t0_step20")
    args = ap.parse_args()
    if args.n % args.batch:
        raise SystemExit("--n must be a multiple of --batch")

    exact_numerics()
    start_run(args.out, n=args.n, batch=args.batch, checkpoint=args.checkpoint, frame=args.frame,
              clean=str(args.clean), radii=list(args.radii))
    policy = load_policy(args.checkpoint)
    scene = FrameScene(StudyFrame.load(args.frame))
    clean = scene.render()
    o = policy.observe(scene.batch(clean))
    with torch.no_grad():
        c1 = policy.context(o)                              # batch 1: the layout the context norms use
    rays = frame_rays(policy, scene, clean)
    stored = np.load(args.clean)["z"]
    if stored.shape[1] < args.n:
        raise SystemExit(f"{args.clean} holds {stored.shape[1]} draws, fewer than --n {args.n}")
    z0 = torch.as_tensor(stored[0, : args.n], device=policy.device)        # the SHARED initial noise

    arrays, terms, thirds = {}, {}, {}
    for family in args.families:
        if family not in rays:
            print(f"{family:<16} skipped: no ray direction at this frame", flush=True)
            continue
        u = tuple(rays[family][slot] for slot in o.cameras)

        def log(r, du, first, family=family):
            print(f"  {family:<16} r {r:>9.4g}  ||Delta o|| {du:>9.4g}  rms||J_G u|| {first:.6g}", flush=True)

        probes = ray_probes(policy, o, u, args.radii, z0, args.batch, log=log)
        for key, value in probes.items():
            arrays[f"{family}/{key}"] = value.astype(np.float32 if value.ndim > 1 else np.float64)
        ladder = curvature_ladder(probes)
        terms[family] = {"ladder": ladder,
                         "sizes": [composite_terms(probes, theta) for theta in args.sizes],
                         "clip_onset": next((float(r) for r, du in zip(probes["radii"], probes["du_norm"],
                                                                      strict=True)
                                             if r > 0 and du < 0.999 * r), None)}
        vlm = vlm_curvature(policy, o, u, c1, third=True)
        thirds[family] = {k: v for k, v in vlm.items() if k not in ("response", "M3_response")}
        finest = ladder[min(ladder)] if ladder else float("nan")
        print(f"{family:<16} M_G^0 (finest eps {min(ladder, default=float('nan')):g}) {finest:.6g}  "
              f"M3_VLM {vlm['M3_VLM']:.6g} (ladder gap {vlm['M3_gap']:.3g})", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "probes.npz", **arrays)
    (args.out / "terms.json").write_text(json.dumps(
        {"o_norm": image_norm(o), "sizes": list(args.sizes), "radii": list(args.radii),
         "families": terms}, indent=1))
    (args.out / "vlm_third.json").write_text(json.dumps(thirds, indent=1))
    scene.close()


if __name__ == "__main__":
    main()
