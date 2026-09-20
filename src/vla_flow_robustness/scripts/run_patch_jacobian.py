"""The image Jacobian J^o of the executed chunk at the study frame, per-patch scores and the two patch directions
(GPU, float32, about 3 minutes and 24 GB for 16 draws).

    python -m vla_flow_robustness.scripts.run_patch_jacobian --out results/patches

J^o is taken along the clean trajectories of --draws shared-noise draws z_0 of noise seed 3 (apart from the cloud
seeds 0, 1 and the flow-step seed 2, so selection and evaluation use independent draws). Writes

    directions.npz   worst_ / random_ {camera, row, col, v, score}: the argmax-s(R) patch over both cameras and a
                     patch drawn uniformly from all 512 (--patch-seed), each with its own v1 (camera slot 0 agent
                     view, 1 wrist; row, col its top-left pixel in the policy's 224 x 224 image, which is mirrored
                     left-right against the upright render). Written first, as soon as J^o is known;
                     its sha256 goes to directions.sha256, so later runs can name the version they used.
    patches.npz      score, iso [cameras, 16, 16], sigma [cameras, 16, 16, 4], v [cameras, 16, 16, 3, 14, 14],
                     pixel [cameras, 224, 224] (frame_analysis/patch_jacobian), images: the clean o [cameras, 3, 224, 224]
    jacobian.npy     with --save-jacobian: J^o [draws, 70, cameras, 3, 224, 224], float32 (1.35 GB; diagnostic)
    validation.json  runtime and peak memory of J^o; score: s(R) of both directions, the median, the top 5 as
                     [camera, grid row, grid col, s] and, per half of the draws, the argmax [camera, grid row, grid col],
                     the correlation of log s(R) and |<v1_a, v1_b>| between the halves' v1 of both chosen patches;
                     score_check: rms_i ||J^o_i v|| / s(R) - 1 per direction; clipping of each PATCH_NORMS level; J^o
                     against forward mode (a random tangent) and against central differences along both directions
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..frame_analysis.clouds import image_change, image_norm
from ..frame_analysis.conditions import PATCH_NORMS
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..frame_analysis.patch_jacobian import (
    central_difference,
    image_jacobian,
    jacobian_vector_product,
    patch_directions,
    pixel_sensitivity,
)
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from ..perturbations.patch_direction import PATCH, apply_direction, unclipped_norm
from .runs import start_run

NOISE_SEED = 3
FD_EPS = (0.1, 0.04, 0.02, 0.01)


def pick(patches, index, slots):
    """Patch `index` of the flattened [cameras, 16, 16] grid -> a direction: camera slot, top-left pixel, v1, s(R)."""
    cam, a, b = np.unravel_index(index, patches["score"].shape)
    return {"camera": slots[cam], "row": int(a * PATCH), "col": int(b * PATCH), "v": patches["v"][cam, a, b],
            "score": float(patches["score"][cam, a, b])}


def save_directions(path, directions):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **{f"{which}_{k}": np.asarray(val) for which, d in directions.items() for k, val in d.items()})
    tmp.replace(path)                  # atomic: a concurrent run never reads a partial file
    path.with_suffix(".sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest() + "\n")


def full_tangent(o, direction):
    """A direction as a tangent over all camera images [cameras, 3, 224, 224]."""
    t = torch.zeros(len(o.cameras), *o.images[0].shape[1:], device=o.images[0].device)
    r, c = direction["row"], direction["col"]
    t[o.cameras.index(direction["camera"]), :, r:r + PATCH, c:c + PATCH] = torch.as_tensor(direction["v"])
    return t


def rel_err(x, ref):
    return float((x - ref).norm() / ref.norm())


def validate(policy, o, jac, z0, directions):
    """score_check, and relative errors of J^o t for draw 0 against forward mode for a random t and against central
    differences, plain and Richardson-extrapolated from eps and eps / 2, along the two directions."""
    z, jac0 = z0[:1], jac[0]
    gen = torch.Generator(device=z0.device).manual_seed(0)
    t = torch.randn(jac0.shape[1:], device=z0.device, generator=gen)
    out = {"jvp_random_tangent": rel_err(jacobian_vector_product(policy, o, z, t), jac0.flatten(1) @ t.flatten())}
    for which, d in directions.items():
        t = full_tangent(o, d)
        rms = (jac.flatten(2) @ t.flatten()).pow(2).sum(1).mean().sqrt()
        out[f"score_check_{which}"] = float(rms) / d["score"] - 1
        ref = jac0.flatten(1) @ t.flatten()
        rows = []
        for eps in FD_EPS:
            coarse, fine = (central_difference(policy, o, z, t, e) for e in (eps, eps / 2))
            rows.append({"eps": eps, "central": rel_err(coarse, ref), "richardson": rel_err((4 * fine - coarse) / 3, ref)})
        out[f"fd_{which}"] = rows
    return out


def split_half(jac, shape, grid):
    """Stability of the selection over two halves of the draws: each half's argmax [camera, grid row, grid col], the
    correlation of log s(R) between halves, and |<v1_a, v1_b>| between the halves for the chosen patches (grid: flat
    patch index)."""
    half = len(jac) // 2
    halves = [{k: val.cpu().numpy() for k, val in patch_directions(jac[part]).items()}
              for part in (slice(None, half), slice(half, None))]
    out = {"split_half_argmax": [[*map(int, np.unravel_index(np.argmax(h["score"]), shape))] for h in halves],
           "split_half_correlation": float(np.corrcoef(*(np.log(h["score"].ravel()) for h in halves))[0, 1])}
    for which, i in grid.items():
        at = np.unravel_index(i, shape)
        out[f"split_half_v1_overlap_{which}"] = float(abs(np.sum(halves[0]["v"][at] * halves[1]["v"][at])))
    return out


def clipping(o, directions):
    """Per direction: the norm where clipping starts and the achieved ||Delta o|| at every PATCH_NORMS level."""
    return {which: {"unclipped_norm": unclipped_norm(o, d),
                    "achieved": {f"{n:g}": image_change(o, apply_direction(o, d, n)) for n in PATCH_NORMS}}
            for which, d in directions.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=16)
    ap.add_argument("--patch-seed", type=int, default=0, help="seed of the random patch")
    ap.add_argument("--rows", type=int, default=5, help="Jacobian rows per backward pass (~0.2 GB each)")
    ap.add_argument("--save-jacobian", action="store_true", help="also write jacobian.npy (1.35 GB at 16 draws)")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--frame", default="object_t5_step40", help="a study frame in frame_analysis/frames")
    args = ap.parse_args()

    exact_numerics()
    start_run(args.out, draws=args.draws, noise_seed=NOISE_SEED, patch_seed=args.patch_seed,
              checkpoint=args.checkpoint, frame=args.frame)
    policy = load_policy(args.checkpoint)
    scene = FrameScene(StudyFrame.load(args.frame))
    o = policy.observe(scene.batch(scene.render()))
    scene.close()
    z0 = policy.noise(args.draws, NOISE_SEED)

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    jac = image_jacobian(policy, o, z0, args.rows)
    cost = {"jacobian_seconds": time.perf_counter() - start, "peak_gb": torch.cuda.max_memory_allocated() / 1e9}
    print(f"J^o {tuple(jac.shape)} in {cost['jacobian_seconds']:.0f} s, peak {cost['peak_gb']:.1f} GB", flush=True)

    gpu = jac.to(policy.device)
    patches = {k: val.float().cpu().numpy() for k, val in patch_directions(gpu).items()}
    shape = patches["score"].shape
    rng = np.random.default_rng(args.patch_seed)
    grid = {"worst": int(np.argmax(patches["score"])), "random": int(rng.integers(patches["score"].size))}
    directions = {which: pick(patches, i, o.cameras) for which, i in grid.items()}
    save_directions(args.out / "directions.npz", directions)
    for which, d in directions.items():
        print(f"{which:<7} camera {d['camera']} row {d['row']:3d} col {d['col']:3d}  s(R) {d['score']:.4g}", flush=True)

    images = np.stack([o.images[s][0].cpu().numpy() for s in o.cameras])
    np.savez(args.out / "patches.npz", **patches, pixel=pixel_sensitivity(gpu).cpu().numpy(), images=images)
    if args.save_jacobian:
        np.save(args.out / "jacobian.npy", jac.numpy())

    ranked = np.argsort(patches["score"], axis=None)[::-1]
    score = {**{which: d["score"] for which, d in directions.items()}, "median": float(np.median(patches["score"])),
             "top5": [[*map(int, np.unravel_index(i, shape)), float(patches["score"].flat[i])] for i in ranked[:5]],
             **split_half(gpu, shape, grid)}
    report = {**cost, "draws": args.draws, "noise_seed": NOISE_SEED, "image_norm": image_norm(o), "score": score,
              "clipping": clipping(o, directions), **validate(policy, o, gpu, z0, directions)}
    (args.out / "validation.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("score", "jvp_random_tangent", "fd_worst", "fd_random")}, indent=1))


if __name__ == "__main__":
    main()
