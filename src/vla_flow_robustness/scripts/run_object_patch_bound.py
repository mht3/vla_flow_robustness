"""Theorem 1 (Delta c known, the tube curvature by the FIXED GRID search) on run_object_patch_examples' object patch,
at every level it reached (GPU, about 40 s per level at the defaults).

    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MUJOCO_GL=egl \
        python -m vla_flow_robustness.scripts.run_object_patch_bound \
        --results results/pi05_libero_finetuned/spatial_t0_step20 --fig figures/pi05_libero_finetuned/spatial_t0_step20

(The expandable allocator: the batch-32 forward of each level runs beside the batch-32, -16 and -8 clean contexts, and
without it fragmentation ran out of memory at the second level.) The inputs must reproduce the examples run's images
exactly and its batch-1 ||Delta c||_F to 1e-3. Per level, as run_context_patch_bound does it for the random patch but
with the tube of run_context_tube --fixed, on the frame's own draws, contexts and batches:

  W2       the executed chunks on run_context_shift's 512 noise draws (seed 0, batch 32) against its clean cloud, W2 and
           the paired RMS;
  T1       on the first --t1-draws of those draws (run_context_bound's 128 by default), Delta c at batch 32 (its
           T1_known);
  T3       curvature.fixed_tube_curvature on the first --tube-draws draws: the centre and the radial pair (and
           --random-dirs fixed boundary directions) at every s of the --s-points grid on [0, 1] ({0, 0.5, 1} by default,
           where the appendix's S_tube is {0, 1/N, ..., 1}), the max, radii by eq. 40; the clean norms ||J^z_k||, tau_l
           of run_context_bound's norms.npz on the same draws; T3 = (h/2) (E (sum_l tau_l M-bar_l)^2)^(1/2) (eq. 41).

B = T1 + T3. Diagnostics, none of which enters B: T3_centre (M-bar at the centre alone), and the measured delta_k on the
same draws, a CHECK: M_real against M-bar (real_above_share, real_over_bar_max), T3_floor (T3 with M-bar raised to
M_real where that is larger, on the same radii) and ||delta_k - delta-hat_k|| <= r_k (inside, err_over_r_max).
Writes <results>/<examples run>/<--out-name>/{<id>.npz, conditions.jsonl} and, for the default --out-name, the
examples figure with the measured W2 and B in the titles (context_example_object_patch_noise_<size>x<size>_bound_...).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..frame_analysis.apriori import apriori_states
from ..frame_analysis.clouds import frame_context, image_change, solve
from ..frame_analysis.context import context_change, layers
from ..frame_analysis.curvature import fixed_tube_curvature
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from ..perturbations.image_direction import apply_image_direction
from ..perturbations.object_patch import noise_direction
from ..plotting import perturbation_grid
from ..robustness_bound.transport import executed, transport
from .run_clouds import display_image
from .run_context_bound import finite, first_order_rms, sample_chunks, savez_atomic
from .run_object_patch_examples import open_frame, out_name
from .runs import start_run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True, help="the frame's results folder")
    ap.add_argument("--fig", type=Path, required=True)
    ap.add_argument("--size", type=int, default=28, help="the examples run's patch side in pixels")
    ap.add_argument("--tube-draws", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16, help="rows of a tube evaluation, a multiple of --tube-draws")
    ap.add_argument("--s-points", type=int, default=3, help="points of the s grid on [0, 1]")
    ap.add_argument("--random-dirs", type=int, default=0, help="fixed random boundary directions of the tube")
    ap.add_argument("--t1-draws", type=int, default=None, help="draws of T1 (default: run_context_bound's)")
    ap.add_argument("--out-name", default="bound", help="the output folder inside the examples run")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    args = ap.parse_args()
    patch_dir = args.results / out_name(args.size)
    out = patch_dir / args.out_name
    shift_run = json.loads((args.results / "context_shift" / "run.json").read_text())
    bound_run = json.loads((args.results / "context_bound" / "run.json").read_text())
    patch_run = json.loads((patch_dir / "run.json").read_text())
    w2_draws, batch, zbatch = int(shift_run["draws"]), int(shift_run["batch"]), int(bound_run["batch"])
    t1_draws = args.t1_draws or int(bound_run["t1_draws"])
    s_grid = tuple(float(v) for v in np.linspace(0, 1, args.s_points))
    norms = {k: v.astype(np.float64)[..., : args.tube_draws]
             for k, v in np.load(args.results / "context_bound" / "norms.npz").items()}
    if (norms["a"].shape[-1] < args.tube_draws or args.batch % args.tube_draws or zbatch < args.tube_draws
            or t1_draws % zbatch or t1_draws > w2_draws):
        raise SystemExit("--tube-draws must be at most the norms' draws and the trajectories' batch, --batch a "
                         "multiple of it, and --t1-draws a multiple of that batch within the W2 draws")
    examples = json.loads((patch_dir / "examples.json").read_text())
    shown = np.load(patch_dir / "examples.npz")
    patch = np.load(patch_dir / "patch.npz")
    cids = sorted(examples, key=lambda c: examples[c]["target_dc"])
    exact_numerics()
    start_run(out, draws=args.tube_draws, batch=args.batch, s_grid=list(s_grid), fixed=True,
              random_dirs=args.random_dirs, check_realized=True, t1_draws=t1_draws, w2_draws=w2_draws,
              frame=shift_run["frame"], target=patch_run["target"], checkpoint=args.checkpoint)

    policy = load_policy(args.checkpoint)
    o, slot, _, _ = open_frame(policy, shift_run["frame"], patch_run["target"], patch_run["camera"])
    region = patch["region"]
    u = noise_direction(o, slot, region, int(patch_run["noise_seed"]))
    h = 1.0 / policy.N

    with torch.no_grad():
        a_clean = np.load(args.results / "context_shift" / "clouds" / "clean.npz")["a"].astype(np.float64)
        z0 = policy.noise(w2_draws, 0)
        c = frame_context(policy, o, batch)
        kv = layers(c)
        kv1 = layers(frame_context(policy, o, 1))                  # the batch-1 contexts the levels were inverted on
        cz = frame_context(policy, o, zbatch)
        z = sample_chunks(policy, cz, z0[:t1_draws], zbatch)
        zt = z[:, : args.tube_draws]
        cd = frame_context(policy, o, args.tube_draws)              # delta-hat at the tube's draws
        cb = cz if args.batch == zbatch else frame_context(policy, o, args.batch)    # the tube's evaluations

    log = out / "conditions.jsonl"
    log.write_text("")
    rows, images, meta = [], {"clean": shown["clean"]}, {}
    for cid in cids:
        start = time.time()
        level = examples[cid]["level"]
        o_prime = apply_image_direction(o, u, level)
        images[cid] = display_image(o_prime.images[slot][0])
        if not np.array_equal(images[cid], shown[cid]):
            raise SystemExit(f"{cid}: the input differs from the image the examples run showed")
        with torch.no_grad():
            dc_fro_1 = context_change(kv1, layers(frame_context(policy, o_prime, 1)))["fro"]
            if abs(dc_fro_1 / examples[cid]["dc_fro"] - 1) > 1e-3:
                raise SystemExit(f"{cid}: ||Delta c||_F {dc_fro_1:.6g} does not reproduce "
                                 f"{examples[cid]['dc_fro']:.6g}")
            c_prime = frame_context(policy, o_prime, batch)
            a_prime = executed(solve(policy, o_prime, z0, batch, c_prime))
            dc_fro = context_change(kv, layers(c_prime))["fro"]
            dc = tuple(t[:1].contiguous() for t in c.change(c_prime))
            del c_prime
            realized = sample_chunks(policy, frame_context(policy, o_prime, zbatch), z0[:zbatch],
                                     zbatch)[:, : args.tube_draws] - zt
        t = transport(a_clean, a_prime)
        t1 = first_order_rms(policy, c, dc, z)
        states = apriori_states(policy, cd, dc, zt)
        err = (realized - states).flatten(2).double().norm(dim=2).cpu().numpy()        # ||delta_k - delta-hat_k||
        tube = fixed_tube_curvature(policy, cb, zt, states, dc, norms["a"], h, s_grid=s_grid,
                                    random_dirs=args.random_dirs, realized=realized)
        first_norm = states.flatten(2).double().norm(dim=2).cpu().numpy()
        del realized, states
        with np.errstate(over="ignore", invalid="ignore"):
            t3 = float(h / 2 * np.sqrt(np.mean(np.sum(norms["tau"] * tube["M_bar"], axis=0) ** 2)))
            t3_centre = float(h / 2 * np.sqrt(np.mean(np.sum(norms["tau"] * tube["M_pred"], axis=0) ** 2)))
            floor = np.maximum(tube["M_bar"], tube["M_real"])
            t3_floor = float(h / 2 * np.sqrt(np.mean(np.sum(norms["tau"] * floor, axis=0) ** 2)))
        savez_atomic(out / f"{cid}.npz", **{k: v.astype(np.float64) for k, v in tube.items()}, first_norm=first_norm,
                     err_norm=err)
        b = t1 + t3
        above = tube["M_real"][1:] > tube["M_bar"][1:] * (1 + 1e-9)
        row = {"id": cid, "k": examples[cid]["k"], "target_dc": examples[cid]["target_dc"], "level": level,
               "dc_fro": dc_fro, "du_norm": image_change(o, o_prime), "w2": float(t["W2"]),
               "paired_rms": float(t["C"]), "T1": t1, "T3": finite(t3), "B": finite(b), "diverged": not np.isfinite(b),
               "T3_centre": finite(t3_centre), "T3_floor": finite(t3_floor),
               "real_above_share": float(np.mean(above)),
               "real_over_bar_max": float(np.max(tube["M_real"][1:] / np.maximum(tube["M_bar"][1:], 1e-300))),
               "inside": bool(np.all(err <= tube["r"] * (1 + 1e-9) + 1e-12)),
               "err_over_r_max": float(np.max(err[1:] / np.maximum(tube["r"][1:], 1e-300))),
               "r_N": float(np.sqrt(np.mean(tube["r"][-1] ** 2))), "seconds": round(time.time() - start, 1)}
        rows.append(row)
        with log.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        meta[cid] = {"dc_fro": dc_fro, "du_norm": row["du_norm"], "w2": row["w2"],
                     "bound": row["B"] if row["B"] is not None else float("inf")}
        print(f"{cid}  ||Delta c||_F {dc_fro:8.1f}  W2 {row['w2']:.4g}  T1 {t1:.4g}  T3 {t3:.4g}  B {b:.4g}  "
              f"(T3 centre {t3_centre:.4g}, floor {t3_floor:.4g}; M_real > M-bar on {row['real_above_share']:.0%} "
              f"of (k, draw), max ratio {row['real_over_bar_max']:.4g}; delta_k inside the tube: {row['inside']}, "
              f"max err/r {row['err_over_r_max']:.3g})  ({row['seconds']} s)", flush=True)
        torch.cuda.empty_cache()
    if rows and args.out_name == "bound":
        name = f"context_example_{out_name(args.size)[8:]}_bound_" + "_".join(f"{r['dc_fro']:.0f}" for r in rows)
        perturbation_grid.plot_object_patch(images, meta, cids, region[:, ::-1], tuple(patch["crop"]), args.fig,
                                            name, camera=patch_run["camera"])
        print(f"wrote {args.fig / name}.pdf", flush=True)


if __name__ == "__main__":
    main()
