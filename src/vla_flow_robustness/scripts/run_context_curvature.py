"""Theorem 1's curvature constants along the PREDICTED segment, a priori, on a finer grid and more draws (GPU).

    python -m vla_flow_robustness.scripts.run_context_curvature \
        --out results/pi05_libero_finetuned/spatial_t0_step20/context_curvature \
        --bound results/pi05_libero_finetuned/spatial_t0_step20/context_bound

run_context_bound reads M_{k,v_k} (eq. 36) along the REALIZED joint segment [delta_k; Delta c], which needs the
perturbed flow: an a posteriori constant, the best case. This run replaces it by the known-Delta-c analogue of
Section 4.2's estimate (eqs. 46-48), along the PREDICTED segment [delta-hat_k; Delta c] with delta-hat_k the
first-order state deviation of the clean flow under the specified Delta c = VLM(o') - VLM(o) (apriori.apriori_states,
the full 50 x 32 state). It is a priori in the flow: nothing here samples the perturbed flow. (Eq. 47 itself, with
Delta c-hat = J_VLM Delta o in the drive and the segment, is run_context_bound's M_est, 16 draws and 5 s-points.)
Per condition of run_context_bound's plan, on the first --draws draws of its z_0 (seed 0):

    M_profile  [S, N, draws]  ||grad^2 u_{t_k}[v_k, v_k]|| at each of --s-points evenly spaced s in [0, 1], at the
                              state z_k + s delta-hat_k and context c + s Delta c (curvature.joint_flow_curvature at
                              one s each), so the grid max and the profile along the segment are both kept;
    forcing    [N, draws]     ||J^c_k Delta c||, the envelope's drive, and first_norm [N+1, draws] ||delta-hat_k||;
    r          [N+1, draws]   the envelope of eq. 37 with M = the grid max.

and conditions.jsonl rows with T3 and B = T1 + T3 (T1 run_context_bound's, on 128 draws), B_64 = T1_64 + T3 with T1
on the same 64 draws, and T3_16_5pt, T3 on the first 16 draws and run_context_bound's 5 s-points, so the ablation
against the realized constant can change one thing at a time. The clean operator norms (||J^z_k||,
tau_l = ||S T_{N,l+1}||, sigma) are recomputed once on the same draws (norms.npz).

Three gates, each on something that must reproduce exactly: Delta c from contexts at the matched batch reproduces
run_context_bound's ||Delta c||_F to 1e-4; the clean norms of the first 16 draws reproduce its norms.npz (same z,
same seeds) to 1e-3; and at flow step 0, where delta_0 = delta-hat_0 = 0 and both segments are [0; Delta c], the
profile on its 5 s-points reproduces its M_known[0] to 1e-3. A rerun resumes.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..frame_analysis.apriori import apriori_states, forcing_norms
from ..frame_analysis.clouds import frame_context
from ..frame_analysis.context import context_change, layers
from ..frame_analysis.curvature import S_GRID, joint_flow_curvature
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..frame_analysis.observe import frame_rays
from ..frame_analysis.operator_norms import clean_norms
from ..models import exact_numerics, load_policy
from ..perturbations.image_direction import apply_image_direction
from ..robustness_bound.flow_deviation import envelope, flow_slack, rms
from ..robustness_bound.transport import executed
from .run_context_bound import finite, sample_chunks, savez_atomic
from .runs import start_run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bound", type=Path, required=True, help="the run_context_bound folder whose plan and T1 to use")
    ap.add_argument("--draws", type=int, default=64)
    ap.add_argument("--s-points", type=int, default=9, help="evenly spaced s in [0, 1] (run_context_bound: 5)")
    ap.add_argument("--norm-batch", type=int, default=8)
    ap.add_argument("--first", type=int, nargs="*", default=(), help="grid indices k to run first")
    args = ap.parse_args()
    run = json.loads((args.bound / "run.json").read_text())
    matched = Path(run["matched"])
    batch = int(run["batch"])
    matched_run = json.loads((matched / "run.json").read_text())
    matched_draws, matched_batch = int(matched_run["draws"]), int(matched_run["batch"])
    if args.draws % batch or args.draws % args.norm_batch or args.draws > matched_draws:
        raise SystemExit("--draws must be a multiple of the batches and at most the matched run's draws")
    s_grid = tuple(float(s) for s in np.linspace(0.0, 1.0, args.s_points))
    plan = [p for p in json.loads((matched / "targets.json").read_text())["plan"] if not p["control"]]
    plan.sort(key=lambda p: p["k"] not in args.first)
    bounds = {json.loads(line)["id"]: json.loads(line)
              for line in (args.bound / "conditions.jsonl").read_text().splitlines()}

    exact_numerics()
    start_run(args.out, bound=str(args.bound.resolve()), draws=args.draws, s_grid=list(s_grid), batch=batch,
              norm_batch=args.norm_batch, checkpoint=run["checkpoint"], frame=run["frame"])
    policy = load_policy(run["checkpoint"])
    scene = FrameScene(StudyFrame.load(run["frame"]))
    clean = scene.render()
    o = policy.observe(scene.batch(clean))
    rays = frame_rays(policy, scene, clean)
    scene.close()
    h = 1.0 / policy.N

    c = frame_context(policy, o, batch)                             # the curvature probes and first-order chains
    cm = frame_context(policy, o, matched_batch)                    # Delta c on the matched run's kernel path
    kv_m = layers(cm)
    z = sample_chunks(policy, c, policy.noise(matched_draws, 0)[: args.draws], batch)

    norms_path = args.out / "norms.npz"
    if norms_path.exists():
        norms = dict(np.load(norms_path))
    else:
        start = time.time()
        cn = frame_context(policy, o, args.norm_batch)
        parts = [clean_norms(policy, cn, z[:, s:s + args.norm_batch]) for s in range(0, args.draws, args.norm_batch)]
        norms = {k: np.concatenate([p[k] for p in parts], -1) for k in parts[0]}
        savez_atomic(norms_path, **norms)
        del cn
        torch.cuda.empty_cache()
        print(f"clean norms on {args.draws} draws ({time.time() - start:.0f} s)", flush=True)
    zero = np.zeros_like(norms["a"])
    old = np.load(args.bound / "norms.npz")                            # the draw alignment, before hours are spent
    n_old = old["a"].shape[-1]
    gap = max(float(np.max(np.abs(norms[k][..., :n_old] / old[k] - 1))) for k in ("a", "tau", "sigma"))
    if gap > 1e-3:
        raise SystemExit(f"the clean norms of the first {n_old} draws differ from run_context_bound's by {gap:.3g}")
    print(f"the first {n_old} draws' clean norms reproduce run_context_bound's to {gap:.2g}", flush=True)
    coarse = [i for i, s in enumerate(s_grid) if np.isclose(s, S_GRID).any()]     # run_context_bound's s-points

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
        states = apriori_states(policy, c, dc, z)                     # delta-hat_k, full state, on the GPU
        forcing, first_norm = forcing_norms(policy, c, dc, z)
        profile = np.stack([joint_flow_curvature(policy, c, z, states, dc, s_grid=(s,)) for s in s_grid])
        t1_64 = rms(executed(states[-1].cpu().numpy()))                 # T1 on these 64 draws: S delta-hat_N
        del states
        record = {"du_norm": 0.0, "h": h, "constants": {"M_flow": profile.max(0), "M_VLM": 0.0}, "dc_hat_norm": dc_fro,
                  "forcing_norm": forcing, "first_order_norm": first_norm, "step_norms": None,
                  "norms": {**norms, "b": zero}}                      # b only ever multiplies eps_c = 0
        t3 = flow_slack(record)
        r = envelope(record)[0]
        like = {**record, "constants": {"M_flow": profile[coarse, :, :n_old].max(0), "M_VLM": 0.0},
                "forcing_norm": forcing[:, :n_old], "first_order_norm": first_norm[:, :n_old],
                "norms": {k: v[..., :n_old] for k, v in record["norms"].items()}}
        t3_like = flow_slack(like)
        realized_k0 = np.load(args.bound / f"{cond['id']}.npz")["M_known"][0]
        k0_gap = float(np.max(np.abs(profile[coarse, 0, :n_old].max(0) / realized_k0 - 1)))
        if k0_gap > 1e-3:
            raise SystemExit(f"{cond['id']}: at k = 0 the profile differs from run_context_bound's M by {k0_gap:.3g}")
        savez_atomic(args.out / f"{cond['id']}.npz", M_profile=profile.astype(np.float32),
                     forcing=np.asarray(forcing, dtype=np.float64), first_norm=np.asarray(first_norm, dtype=np.float64),
                     r=r.astype(np.float64))
        b = ref["T1_known"] + t3
        peak = profile.argmax(0)
        nan = bool(np.isnan(profile).any())
        row = {"id": cond["id"], "family": cond["family"], "k": cond["k"], "dc_fro": dc_fro, "T1": ref["T1_known"],
               "T3": finite(t3), "B": finite(b), "diverged": not nan and not np.isfinite(b), "nan": nan,
               "T1_64": t1_64, "B_64": finite(t1_64 + t3), "T3_16_5pt": finite(t3_like), "k0_gap": k0_gap,
               "M_median": None if nan else float(np.median(profile.max(0))),
               "argmax_s_share_interior": float(np.mean((peak > 0) & (peak < len(s_grid) - 1))),
               "seconds": round(time.time() - start, 1)}
        with log.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"{cond['id']:<26} ||dc||_F {dc_fro:9.4g}  T3 {t3:.4g} (16 draws, 5 points {t3_like:.4g}; realized "
              f"{ref['T3_known']})  B {b:.4g}  ({row['seconds']} s)", flush=True)


if __name__ == "__main__":
    main()
