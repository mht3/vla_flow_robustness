"""What a given context direction can actually do to the policy: the spectrum of the map it has to pass through (GPU).

    python -m vla_flow_robustness.scripts.run_context_spectrum --out results/<model>/<frame>/context_spectrum \
        --clean results/<model>/<frame>/flow_steps/clean.npz --frame spatial_t0_step20

The linearised map from a context change to the executed action chunk, G = S T_{N,1} J^c, is 70 x 5.3 million. Its
largest singular value is the sigma of the bound's backbone term. Its SMALLEST one certifies nothing by itself:
almost every direction in context space lies in G's null space and moves the policy not at all.

The quantity that decides whether a direction matters is how much of it survives the projection onto G's
70-dimensional row space. This run reports, for each direction of interest, that fraction, the realised gain
||G Delta c|| / ||Delta c||, and the certified lower bound sigma_min * ||P_row Delta c|| -- alongside the full
70-value spectrum, so the conditioning behind those numbers is visible rather than assumed.

Directions compared: the real perturbation rays at a common ||Delta o||, and the isotropy experiment's op-matched
Gaussian, which is the direction a bound over all of context space would have to cover.

Writes spectrum.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..frame_analysis.clouds import frame_context, image_change
from ..frame_analysis.conditions import ray_condition
from ..frame_analysis.context import context_change, layers
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..frame_analysis.inversion import bad_direction, block_norms, masked
from ..frame_analysis.observe import frame_rays, observe_condition
from ..frame_analysis.operator_norms import context_spectrum
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from .runs import start_run

RAYS = ("gaussian_blur", "noise", "zoom", "contrast", "brightness")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--clean", type=Path, required=True, help="clean.npz of a finished run_flow_steps")
    ap.add_argument("--size", type=float, default=50.0, help="the common ||Delta o|| the rays are compared at")
    ap.add_argument("--draws", type=int, default=8)
    ap.add_argument("--batch", type=int, default=10, help="executed coordinates swept at once; must divide 70")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--frame", default="spatial_t0_step20")
    args = ap.parse_args()

    exact_numerics()
    args.out.mkdir(parents=True, exist_ok=True)
    start_run(args.out, size=args.size, draws=args.draws, batch=args.batch, checkpoint=args.checkpoint,
              frame=args.frame, clean=str(args.clean.resolve()))
    policy = load_policy(args.checkpoint)
    scene = FrameScene(StudyFrame.load(args.frame))
    clean = scene.render()
    o = policy.observe(scene.batch(clean))
    rays = frame_rays(policy, scene, clean)

    c1 = frame_context(policy, o, 1)
    keep = c1.pad[0].bool().view(1, 1, -1, 1)
    c_layers = layers(c1)
    tangents, meta = {}, {}
    for family in RAYS:
        o_p = observe_condition(policy, scene, clean, ray_condition(family, args.size), None, rays)
        c_p = frame_context(policy, o_p, 1)
        tangents[family] = masked(c1.change(c_p), keep)
        meta[family] = {"du_norm": image_change(o, o_p), **context_change(c_layers, layers(c_p))}
        del c_p
        torch.cuda.empty_cache()
    # the isotropy experiment's direction, op-matched to brightness: scale free for a gain, so the size is arbitrary
    tangents["gaussian_latent"] = masked(bad_direction(policy, c1, meta["brightness"]["op"], seed=0), keep)
    meta["gaussian_latent"] = {"du_norm": float("nan"), **block_norms(tangents["gaussian_latent"], c1.pad)}
    del c1
    torch.cuda.empty_cache()

    z = torch.as_tensor(np.load(args.clean)["z"][:, : args.draws], device=policy.device)
    if z.shape[-1] != 32:
        raise SystemExit(f"{args.clean} is {z.shape[-1]}-channel: the full 32-channel state is needed")
    c_rows = frame_context(policy, o, args.batch)
    print(f"sweeping {args.draws} draws, {args.batch} executed coordinates at a time", flush=True)
    res = context_spectrum(policy, c_rows, z, tangents)

    sv = np.stack(res["singular_values"])                      # [draws, 70], ascending
    out = {"size": args.size, "draws": args.draws, "context_dim": int(sum(t.numel() for t in tangents["brightness"])),
           "sigma_max": {"median": float(np.median(sv[:, -1])), "per_draw": sv[:, -1].tolist()},
           "sigma_min": {"median": float(np.median(sv[:, 0])), "per_draw": sv[:, 0].tolist()},
           "condition": float(np.median(sv[:, -1] / np.maximum(sv[:, 0], 1e-30))),
           "spectrum_median": np.median(sv, axis=0).tolist(), "directions": {}}
    print(f"\nsigma_max {out['sigma_max']['median']:.4g}   sigma_min {out['sigma_min']['median']:.4g}   "
          f"condition {out['condition']:.4g}\n", flush=True)
    print(f"{'direction':<18}{'||Dc||_F':>10}{'F/op':>7}{'gain':>11}{'row frac':>10}{'certified':>11}{'ratio':>8}")
    for name in tangents:
        rows = res["tangents"][name]
        e = {k: float(np.median([r[k] for r in rows])) for k in ("gain", "row_fraction", "certified", "response")}
        e.update({k: meta[name][k] for k in ("du_norm", "fro", "op")}, fro_over_op=meta[name]["fro"] / meta[name]["op"])
        out["directions"][name] = e
        print(f"{name:<18}{e['fro']:10.4g}{e['fro_over_op']:7.2f}{e['gain']:11.4g}{e['row_fraction']:10.5f}"
              f"{e['certified']:11.4g}{e['gain'] / e['certified'] if e['certified'] else float('nan'):8.2f}")
    (args.out / "spectrum.json").write_text(json.dumps(out, indent=1))
    scene.close()


if __name__ == "__main__":
    main()
