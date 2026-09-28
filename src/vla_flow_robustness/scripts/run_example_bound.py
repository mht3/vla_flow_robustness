"""Theorem 1 (Delta c known, the tube curvature by the FIXED GRID search) at every input of an examples run: the
object patch of run_object_patch_examples or the one-camera rays of run_camera_ray_examples (GPU, about 1.5 min per
input with 7 s-points and 4 random directions; 1 min with the defaults, 5 s-points and 2 directions).

    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MUJOCO_GL=egl \
        python -m vla_flow_robustness.scripts.run_example_bound \
        --results results/pi05_libero_finetuned/spatial_t0_step20 --examples context_camera_rays_wrist \
        --fig figures/pi05_libero_finetuned/spatial_t0_step20

(The expandable allocator: the batch-32 forward of each input runs beside the batch-32, -16 and -8 clean contexts, and
without it fragmentation ran out of memory at the second input.) Every input is the examples run's own: the saved
perturbed camera image of run_object_patch_ops_examples (perturbed.npz), or o' = clip(o + level u) along the run's
direction u (the object patch's noise, rebuilt from patch.npz and the run's seed, or a ray from directions.npz); it
must reproduce the examples run's image exactly and its batch-1 ||Delta c||_F to 1e-3. Per input,
on the frame's own draws, contexts and batches (run_context_shift, run_context_bound):

  W2       the executed chunks on run_context_shift's 512 noise draws (seed 0, batch 32) against its clean cloud, W2 and
           the paired RMS;
  T1       on the first --t1-draws of those draws (run_context_bound's 128 by default), Delta c at batch 32 (its
           T1_known);
  T3       curvature.fixed_tube_curvature on the first --tube-draws draws: the centre, the radial pair and --random-dirs
           fixed boundary directions at every s of the --s-points grid on [0, 1], the max, radii by eq. 40; the clean
           norms ||J^z_k||, tau_l of run_context_bound's norms.npz on the same draws;
           T3 = (h/2) (E (sum_l tau_l M-bar_l)^2)^(1/2) (eq. 41).

B = T1 + T3. Diagnostics, none of which enters B: T3_centre (M-bar at the centre alone), and the measured delta_k on the
same draws, a CHECK: M_real against M-bar (real_above_share, real_over_bar_max), T3_floor (T3 with M-bar raised to
M_real where that is larger, on the same radii) and ||delta_k - delta-hat_k|| <= r_k (inside, err_over_r_max).
Writes <examples run>/<--out-name>/{<id>.npz, conditions.jsonl} and, for the default --out-name, the examples figures
with the measured W2 and B in the titles (context_example_..._bound_<levels>.pdf). A rerun resumes: an input already in
conditions.jsonl, at the same level, is not bounded again.
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from ..frame_analysis.apriori import apriori_states
from ..frame_analysis.clouds import frame_context, image_change, solve
from ..frame_analysis.context import context_change, layers
from ..frame_analysis.curvature import S_GRID, fixed_tube_curvature
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from ..perturbations.image_direction import apply_image_direction
from ..perturbations.object_patch import noise_direction
from ..plotting import perturbation_grid
from ..robustness_bound.transport import executed, transport
from .make_context_mass import jsonl
from .run_clouds import display_image
from .run_context_bound import finite, first_order_rms, sample_chunks, savez_atomic
from .run_object_patch_examples import camera_slot
from .runs import start_run


def inputs(folder, run, o, slot, examples):
    """cid -> o' of an examples run: the saved perturbed camera image of run_object_patch_ops_examples
    (perturbed.npz), else o + level u along the run's direction (directions)."""
    if (folder / "perturbed.npz").exists():
        saved = np.load(folder / "perturbed.npz")

        def build(cid):
            images = list(o.images)
            images[slot] = torch.as_tensor(saved[cid], dtype=o.images[slot].dtype, device=o.images[slot].device)[None]
            return replace(o, images=tuple(images))

        return build
    rays = directions(folder, run, o, slot)
    return lambda cid: apply_image_direction(o, rays[examples[cid].get("direction", "patch")], examples[cid]["level"])


def level_of(ex):
    """An examples entry's size: the ray's level, or an operator's strength (run_object_patch_ops_examples)."""
    return ex["level"] if "level" in ex else ex["strength"]


def directions(folder, run, o, slot):
    """{direction name: u} of an examples run: "patch" for an object patch, else each ray of directions.npz."""
    if (folder / "patch.npz").exists():
        return {"patch": noise_direction(o, slot, np.load(folder / "patch.npz")["region"], int(run["noise_seed"]))}
    saved = np.load(folder / "directions.npz")
    out = {}
    for name in saved.files:
        u = [torch.zeros_like(img) for img in o.images]
        u[slot] = torch.as_tensor(saved[name], dtype=u[slot].dtype, device=u[slot].device)[None]
        out[name] = tuple(u)
    return out


def plot(folder, images, meta, cids, camera, fig, stem):
    """The examples figures with the bound in the titles: the object patch up close, or one row per ray family."""
    if (folder / "patch.npz").exists():
        patch = np.load(folder / "patch.npz")
        name = f"context_example_{stem}_bound_" + "_".join(f"{meta[c]['dc_fro']:.0f}" for c in cids)
        perturbation_grid.plot_object_patch({"clean": images["clean"], **{c: images[c] for c in cids}}, meta, cids,
                                            patch["region"][:, ::-1], tuple(patch["crop"]), fig, name, camera=camera)
        return [name]
    names = []
    for family in dict.fromkeys(meta[c]["family"] for c in cids):
        ids = [c for c in cids if meta[c]["family"] == family]
        name = f"context_example_{camera}_{family}_bound_" + "_".join(f"{meta[c]['dc_fro']:.0f}" for c in ids)
        perturbation_grid.plot_pair({f"clean__{camera}": images["clean"], **{f"{c}__{camera}": images[c] for c in ids}},
                                    meta, ids, fig, name, cameras=(camera,))
        names.append(name)
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True, help="the frame's results folder")
    ap.add_argument("--examples", required=True, help="the examples run's folder inside --results")
    ap.add_argument("--fig", type=Path, required=True)
    ap.add_argument("--tube-draws", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16, help="rows of a tube evaluation, a multiple of --tube-draws")
    ap.add_argument("--s-points", type=int, default=len(S_GRID), help="points of the s grid on [0, 1]")
    ap.add_argument("--random-dirs", type=int, default=2, help="fixed random boundary directions of the tube")
    ap.add_argument("--t1-draws", type=int, default=None, help="draws of T1 (default: run_context_bound's)")
    ap.add_argument("--out-name", default="bound", help="the output folder inside the examples run")
    ap.add_argument("--families", nargs="+", default=None, help="only these families' inputs (default: all)")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    args = ap.parse_args()
    folder = args.results / args.examples
    out = folder / args.out_name
    shift_run = json.loads((args.results / "context_shift" / "run.json").read_text())
    bound_run = json.loads((args.results / "context_bound" / "run.json").read_text())
    run = json.loads((folder / "run.json").read_text())
    w2_draws, batch, zbatch = int(shift_run["draws"]), int(shift_run["batch"]), int(bound_run["batch"])
    t1_draws = args.t1_draws or int(bound_run["t1_draws"])
    s_grid = tuple(float(v) for v in np.linspace(0, 1, args.s_points))
    norms = {k: v.astype(np.float64)[..., : args.tube_draws]
             for k, v in np.load(args.results / "context_bound" / "norms.npz").items()}
    if (norms["a"].shape[-1] < args.tube_draws or args.batch % args.tube_draws or zbatch < args.tube_draws
            or t1_draws % zbatch or t1_draws > w2_draws):
        raise SystemExit("--tube-draws must be at most the norms' draws and the trajectories' batch, --batch a "
                         "multiple of it, and --t1-draws a multiple of that batch within the W2 draws")
    examples = json.loads((folder / "examples.json").read_text())
    shown = np.load(folder / "examples.npz")
    camera = run["camera"]

    def shown_image(key):
        return shown[key] if key in shown.files else shown[f"{key}__{camera}"]

    cids = sorted((c for c in examples
                   if args.families is None or examples[c].get("family", args.examples) in args.families),
                  key=lambda c: (examples[c].get("family", ""), examples[c]["target_dc"]))
    if not cids:
        raise SystemExit(f"no input of {args.examples} is of the families {args.families}")
    exact_numerics()
    # an object patch's run is named by its object, a rays run by its folder (the keys run_object_patch_bound wrote)
    named = {"target": run["target"]} if "target" in run else {"examples": args.examples}
    start_run(out, draws=args.tube_draws, batch=args.batch, s_grid=list(s_grid), fixed=True,
              random_dirs=args.random_dirs, check_realized=True, t1_draws=t1_draws, w2_draws=w2_draws,
              frame=shift_run["frame"], **named, checkpoint=args.checkpoint)

    policy = load_policy(args.checkpoint)
    scene = FrameScene(StudyFrame.load(shift_run["frame"]))
    o = policy.observe(scene.batch(scene.render()))
    scene.close()
    slot = camera_slot(o, camera)
    perturbed = inputs(folder, run, o, slot, examples)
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
    done = {r["id"]: r for r in jsonl(log)}           # a rerun resumes: an input already bounded keeps its row
    images, meta = {"clean": shown_image("clean")}, {}
    for cid in cids:
        start = time.time()
        ex = examples[cid]
        if cid in done:
            r = done[cid]
            if r["level"] != level_of(ex):
                raise SystemExit(f"{cid}: the examples run has moved its level since it was bounded")
            images[cid] = shown_image(cid)
            meta[cid] = {"family": r.get("family", ex.get("family", args.examples)), "dc_fro": r["dc_fro"],
                         "du_norm": r["du_norm"], "w2": r["w2"], "bound": float("inf") if r["B"] is None else r["B"]}
            continue
        o_prime = perturbed(cid)
        images[cid] = display_image(o_prime.images[slot][0])
        if not np.array_equal(images[cid], shown_image(cid)):
            raise SystemExit(f"{cid}: the input differs from the image the examples run showed")
        with torch.no_grad():
            dc_fro_1 = context_change(kv1, layers(frame_context(policy, o_prime, 1)))["fro"]
            if abs(dc_fro_1 / ex["dc_fro"] - 1) > 1e-3:
                raise SystemExit(f"{cid}: ||Delta c||_F {dc_fro_1:.6g} does not reproduce {ex['dc_fro']:.6g}")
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
        row = {"id": cid, "family": ex.get("family", args.examples), "k": ex.get("k"), "target_dc": ex["target_dc"],
               "level": level_of(ex), "dc_fro": dc_fro, "du_norm": image_change(o, o_prime), "w2": float(t["W2"]),
               "paired_rms": float(t["C"]), "T1": t1, "T3": finite(t3), "B": finite(b), "diverged": not np.isfinite(b),
               "T3_centre": finite(t3_centre), "T3_floor": finite(t3_floor),
               "real_above_share": float(np.mean(above)),
               "real_over_bar_max": float(np.max(tube["M_real"][1:] / np.maximum(tube["M_bar"][1:], 1e-300))),
               "inside": bool(np.all(err <= tube["r"] * (1 + 1e-9) + 1e-12)),
               "err_over_r_max": float(np.max(err[1:] / np.maximum(tube["r"][1:], 1e-300))),
               "r_N": float(np.sqrt(np.mean(tube["r"][-1] ** 2))), "seconds": round(time.time() - start, 1)}
        with log.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        meta[cid] = {"family": row["family"], "dc_fro": dc_fro, "du_norm": row["du_norm"], "w2": row["w2"],
                     "bound": row["B"] if row["B"] is not None else float("inf")}
        print(f"{cid}  ||Delta c||_F {dc_fro:8.1f}  W2 {row['w2']:.4g}  T1 {t1:.4g}  T3 {t3:.4g}  B {b:.4g}  "
              f"(T3 centre {t3_centre:.4g}, floor {t3_floor:.4g}; M_real > M-bar on {row['real_above_share']:.0%} "
              f"of (k, draw), max ratio {row['real_over_bar_max']:.4g}; delta_k inside the tube: {row['inside']}, "
              f"max err/r {row['err_over_r_max']:.3g})  ({row['seconds']} s)", flush=True)
        torch.cuda.empty_cache()
    if meta and args.out_name == "bound" and not (folder / "perturbed.npz").exists():   # operator runs: the table
        for name in plot(folder, images, meta, list(meta), camera, args.fig, args.examples[8:]):
            print(f"wrote {args.fig / name}.pdf", flush=True)


if __name__ == "__main__":
    main()
