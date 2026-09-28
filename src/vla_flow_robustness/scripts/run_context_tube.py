"""Theorem 1 with the TUBE curvature (paper draft 21, eqs. 35-41): Delta c known, delta_k anywhere in the tube (GPU).

    python -m vla_flow_robustness.scripts.run_context_tube \
        --out results/pi05_libero_finetuned/spatial_t0_step20/context_tube \
        --bound results/pi05_libero_finetuned/spatial_t0_step20/context_bound \
        --predicted results/pi05_libero_finetuned/spatial_t0_step20/context_curvature_5pt

The first-order prediction delta-hat_{k+1} = J^z_k delta-hat_k + J^c_k Delta c (apriori.apriori_states) is the tube's
centre; its radius starts at r_0 = 0 and grows as r_{k+1} = ||J^z_k||_op r_k + (h/2) M-bar_k, with

    M-bar_k = sup over s in [0, 1] and ||d - delta-hat_k||_F <= r_k of ||grad^2 u(x_k + s w)[w, w]||_F,  w = (d, Delta c),

which curvature.tube_flow_curvature estimates by projected gradient ascent over d on --s-points of s (from below).
Theorem 1's nonlinear term is then T3 = (h/2) (E (sum_l ||S T_{N,l+1}||_op M-bar_l)^2)^(1/2), and B = T1 + T3 with T1
run_context_bound's (128 draws). Nothing here runs the perturbed flow: the tube covers every delta_k the induction
admits, which is the claim of the tube theorem.

||J^z_k||_op and tau_l = ||S T_{N,l+1}||_op are the clean norms on the same draws (the first --draws of seed 0): the
predicted run's with --predicted, else run_context_bound's norms.npz (the same power iterations on the same draws;
identical on spatial_t0_step20). Gates: ||Delta c||_F reproduces run_context_bound's to 1e-4; the centres
||delta-hat_k|| reproduce run_context_bound's first_norm to 1e-3 where it saved one (--no-curvature); and with
--predicted, at every step the tube's centre value reproduces the predicted run's directional constant times
||w-hat_k||^2 = ||delta-hat_k||^2 + ||Delta c||^2 to 1e-3 (same draws, same s-grid: at radius 0 the tube IS the
predicted segment). Writes <id>.npz (M_bar, M_pred, r, profile, gain, first_norm) and conditions.jsonl. A rerun
resumes.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..frame_analysis.apriori import apriori_states
from ..frame_analysis.clouds import frame_context
from ..frame_analysis.context import context_change, layers
from ..frame_analysis.curvature import S_GRID, fixed_tube_curvature, masked_context, row_norm, tube_flow_curvature
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..frame_analysis.observe import frame_rays
from ..models import exact_numerics, load_policy
from ..perturbations.image_direction import apply_image_direction
from .run_context_bound import finite, sample_chunks, savez_atomic
from .runs import start_run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bound", type=Path, required=True, help="run_context_bound's folder: its plan, layout and T1")
    ap.add_argument("--predicted", type=Path, default=None,
                    help="run_context_curvature's default folder (norms and the centre gate); default: none, the "
                         "norms from --bound")
    ap.add_argument("--draws", type=int, default=16, help="the predicted run's draws, so tube >= directional there")
    ap.add_argument("--batch", type=int, default=16, help="batch of the evaluations")
    ap.add_argument("--hvp-batch", type=int, default=4, help="batch of the forward-over-reverse products")
    ap.add_argument("--steps", type=int, default=2, help="projected ascent steps per flow step and s")
    ap.add_argument("--moving-point", action="store_true",
                    help="add the evaluation point's motion to the ascent direction (one more product per step)")
    ap.add_argument("--s-points", type=int, default=len(S_GRID), help="points of the s grid on [0, 1]")
    ap.add_argument("--refine-interior", action="store_true", help="also search around interior peaks of the s grid")
    ap.add_argument("--starts", type=int, default=0,
                    help="extra ascent chains per s: the two radial boundary points, then random boundary points")
    ap.add_argument("--fixed", action="store_true",
                    help="the FIXED GRID search (curvature.fixed_tube_curvature): the centre, the radial pair and "
                         "--random-dirs fixed boundary directions at every s, the max; --batch is then the rows of an "
                         "evaluation, a multiple of --draws")
    ap.add_argument("--random-dirs", type=int, default=0, help="with --fixed: fixed random boundary directions")
    ap.add_argument("--check-realized", action="store_true",
                    help="DIAGNOSTIC: run the perturbed flow on the same draws and record ||delta_k - delta-hat_k|| "
                         "against r_k (err_norm, inside); no bound reads it")
    ap.add_argument("--first", type=int, nargs="*", default=(), help="grid indices k to run first")
    ap.add_argument("--only", nargs="*", default=None, help="run only these condition ids (a timing probe)")
    args = ap.parse_args()
    run = json.loads((args.bound / "run.json").read_text())
    matched = Path(run["matched"])
    zbatch = int(run["batch"])
    matched_run = json.loads((matched / "run.json").read_text())
    matched_draws, matched_batch = int(matched_run["draws"]), int(matched_run["batch"])
    plan = [p for p in json.loads((matched / "targets.json").read_text())["plan"] if not p["control"]]
    if args.only is not None:
        plan = [p for p in plan if p["id"] in args.only]
    plan.sort(key=lambda p: p["k"] not in args.first)
    bounds = {json.loads(line)["id"]: json.loads(line)
              for line in (args.bound / "conditions.jsonl").read_text().splitlines()}
    s_grid = S_GRID if args.s_points == len(S_GRID) else tuple(float(v) for v in np.linspace(0, 1, args.s_points))
    if args.predicted is not None and s_grid != S_GRID:
        raise SystemExit("the centre gate against --predicted needs its s grid: drop --predicted or --s-points")
    norm_dir = args.predicted if args.predicted is not None else args.bound
    norms = {k: v.astype(np.float64)[..., : args.draws] for k, v in np.load(norm_dir / "norms.npz").items()}
    if args.fixed and (norms["a"].shape[-1] < args.draws or args.batch % args.draws):
        raise SystemExit("--fixed: --draws must be at most the norms' draws and --batch a multiple of --draws")
    if not args.fixed and (norms["a"].shape[-1] < args.draws or args.draws % args.batch or args.batch % args.hvp_batch):
        raise SystemExit("--draws must be at most the predicted run's norm draws and a multiple of --batch, and "
                         "--batch a multiple of --hvp-batch")

    exact_numerics()
    start_run(args.out, bound=str(args.bound.resolve()),
              predicted=None if args.predicted is None else str(args.predicted.resolve()), draws=args.draws,
              batch=args.batch, hvp_batch=args.hvp_batch, steps=args.steps, moving_point=args.moving_point,
              s_grid=list(s_grid), checkpoint=run["checkpoint"], frame=run["frame"],
              **{k: v for k, v in (("refine_interior", args.refine_interior), ("starts", args.starts),
                                   ("check_realized", args.check_realized), ("fixed", args.fixed),
                                   ("random_dirs", args.random_dirs)) if v})   # recorded only when set, so a
    # default run matches the run.json of runs made before these options existed and resumes
    policy = load_policy(run["checkpoint"])
    scene = FrameScene(StudyFrame.load(run["frame"]))
    clean = scene.render()
    o = policy.observe(scene.batch(clean))
    rays = frame_rays(policy, scene, clean)
    scene.close()
    h = 1.0 / policy.N

    z = sample_chunks(policy, frame_context(policy, o, zbatch), policy.noise(matched_draws, 0)[:zbatch],
                      zbatch)[:, : args.draws]                                    # the other runs' first draws
    cb = frame_context(policy, o, args.batch)
    cz = frame_context(policy, o, args.draws) if args.fixed else cb      # delta-hat at the draws (--fixed: rows > draws)
    ch = None if args.fixed else frame_context(policy, o, args.hvp_batch)     # the ascent's products only
    cm = frame_context(policy, o, matched_batch)                                  # Delta c on the matched path
    kv_m = layers(cm)

    log = args.out / "conditions.jsonl"
    done = set()
    if log.exists():                    # a run killed mid-write leaves a torn last line: drop it and redo that one
        good = []
        for line in log.read_text().splitlines():
            try:
                done.add(json.loads(line)["id"])
                good.append(line)
            except (json.JSONDecodeError, KeyError):
                print(f"dropping a torn line of {log.name}", flush=True)
        log.write_text("".join(g + "\n" for g in good))
    for cond in plan:
        if cond["id"] in done:
            continue
        start = time.time()
        ref = bounds[cond["id"]]
        o_prime = apply_image_direction(o, rays[cond["family"]], cond["level"])
        cm_prime = frame_context(policy, o_prime, matched_batch)
        dc = tuple(t[:1].contiguous() for t in cm.change(cm_prime))
        dc_fro = context_change(kv_m, layers(cm_prime))["fro"]
        del cm_prime
        if abs(dc_fro / ref["dc_fro"] - 1) > 1e-4:
            raise SystemExit(f"{cond['id']}: ||Delta c||_F {dc_fro:.8g} does not reproduce {ref['dc_fro']:.8g}")
        rho = float(row_norm(masked_context(cb, dc))[0])
        states = apriori_states(policy, cz, dc, z)                                   # delta-hat_k, the tube centres
        first_norm = states.flatten(2).double().norm(dim=2).cpu().numpy()            # ||delta-hat_k|| [N+1, draws]
        saved = args.bound / f"{cond['id']}.npz"
        if saved.exists() and "first_norm" in np.load(saved):
            gap = float(np.max(np.abs(first_norm[1:] / np.load(saved)["first_norm"][1:, : args.draws] - 1)))
            if gap > 1e-3:
                raise SystemExit(f"{cond['id']}: the tube's centres differ from run_context_bound's by {gap:.3g}")
        realized, extra = None, {}
        if args.check_realized:          # the measured delta_k on the same draws: a CHECK, never in the bound
            realized = sample_chunks(policy, frame_context(policy, o_prime, zbatch),
                                     policy.noise(matched_draws, 0)[:zbatch], zbatch)[:, : args.draws] - z
            extra = {"err_norm": (realized - states).flatten(2).double().norm(dim=2).cpu().numpy(),  # ||d - d-hat||
                     "delta_norm": realized.flatten(2).double().norm(dim=2).cpu().numpy()}
        if args.fixed:
            tube = fixed_tube_curvature(policy, cb, z, states, dc, norms["a"], h, s_grid=s_grid,
                                        random_dirs=args.random_dirs,
                                        realized=realized)
        else:
            tube = tube_flow_curvature(policy, cb, ch, z, states, dc, norms["a"], h, s_grid=s_grid, steps=args.steps,
                                       moving_point=args.moving_point, refine_interior=args.refine_interior,
                                       starts=args.starts)
        del realized
        del states
        k0_gap = None
        if args.predicted is not None:  # at every step: the centre value is the predicted run's constant x ||w-hat||^2
            pred = np.load(args.predicted / f"{cond['id']}.npz")
            centre = pred["M_profile"].max(0)[:, : args.draws] * (pred["first_norm"][:-1, : args.draws] ** 2 + rho**2)
            k0_gap = float(np.max(np.abs(tube["M_pred"] / centre - 1)))
            if k0_gap > 1e-3:
                raise SystemExit(f"{cond['id']}: the tube's centre differs from the predicted run by {k0_gap:.3g}")
        with np.errstate(over="ignore", invalid="ignore"):
            inner = np.sum(norms["tau"] * tube["M_bar"], axis=0)                     # sum_l tau_l M-bar_l per draw
            t3 = float(h / 2 * np.sqrt(np.mean(inner ** 2)))
            t3_e0 = float(h / 2 * np.sqrt(np.mean(np.sum(norms["tau"] * tube["M_pred"], axis=0) ** 2)))
        savez_atomic(args.out / f"{cond['id']}.npz", **{k: v.astype(np.float64) for k, v in tube.items()},
                     first_norm=first_norm, **extra)
        b = ref["T1_known"] + t3
        row = {"id": cond["id"], "family": cond["family"], "k": cond["k"], "dc_fro": dc_fro, "rho_masked": rho,
               "T1": ref["T1_known"], "T3": finite(t3), "B": finite(b), "diverged": not np.isfinite(b),
               "T3_centre": finite(t3_e0), "gain_max": float(np.nanmax(tube["gain"])),
               "gain_median": float(np.nanmedian(tube["gain"])),
               "winner_share": [float(np.mean(tube["winner"][1:] == c)) for c in range(int(tube["winner"].max()) + 1)], "r_N": float(np.sqrt(np.mean(tube["r"][-1] ** 2))),
               "k0_gap": k0_gap, "seconds": round(time.time() - start, 1)}
        if "M_real" in tube:             # the check against the measured delta_k: how often, and by how much, its own
            # curvature exceeds the a-priori M-bar, and T3 with M-bar floored there (the "floored" variant, same radii)
            above = tube["M_real"][1:] > tube["M_bar"][1:] * (1 + 1e-9)
            row["real_above_share"] = float(np.mean(above))
            row["real_over_bar_max"] = float(np.max(tube["M_real"][1:] / np.maximum(tube["M_bar"][1:], 1e-300)))
            with np.errstate(over="ignore", invalid="ignore"):
                floor = np.maximum(tube["M_bar"], tube["M_real"])
                row["T3_floor"] = finite(float(h / 2 * np.sqrt(np.mean(np.sum(norms["tau"] * floor, 0) ** 2))))
        if extra:
            row["inside"] = bool(np.all(extra["err_norm"] <= tube["r"] * (1 + 1e-9) + 1e-12))
            row["err_over_r_max"] = float(np.max(extra["err_norm"][1:] / np.maximum(tube["r"][1:], 1e-300)))
        with log.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"{cond['id']:<26} ||dc||_F {dc_fro:9.4g}  T3 tube {t3:.4g} (centre {t3_e0:.4g})  gain max {row['gain_max']:.3f}  r_N {row['r_N']:.3g}  ({row['seconds']} s)",
              flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
