"""Theorem 1 at run_context_shift's matched ||Delta c||_F points, with the context change known and estimated (GPU).

    python -m vla_flow_robustness.scripts.run_context_bound \
        --out results/pi05_libero_finetuned/spatial_t0_step20/context_bound \
        --matched results/pi05_libero_finetuned/spatial_t0_step20/context_shift --frame spatial_t0_step20

Two readings of the same theorem (eq. 41) per condition:

KNOWN Delta c = VLM(o') - VLM(o). T2 drops out (M^VLM = 0) and B_known = T1 + T3 with
    T1 = (E || sum_l S T_{N,l+1} J^c_l Delta c ||^2)^(1/2),
    T3 = (h/2) (E (sum_l tau_l M_{l,v_l} (r_l^2 + ||Delta c||^2))^2)^(1/2),
    r_0 = 0,  r_{k+1} = ||J^z_k|| r_k + ||J^c_k Delta c|| + (h/2) M_{k,v_k} (r_k^2 + ||Delta c||^2)   (eq. 40, eps_c = 0),
  and M_{k,v_k} of eq. 38 along the REALIZED v_k = [delta_k; Delta c] / ||.||, maxed over S_GRID.

ESTIMATED Delta c-hat = J_VLM Delta o (paper draft 19, A.4, eqs. 62-66): B_est = T1 + T2 + T3 with Delta c-hat in T1
  and in the drive of eq. 65, T2 = eps_c (E sigma^2)^(1/2), eps_c = (M^VLM / 2) ||Delta o||^2 and rho_c = ||Delta c-hat||_F
  + eps_c. M^VLM (eq. 62) is the sup along the segment o + s Delta o, taken as the max over S_GRID of the backbone's
  curvature along v_o at the base points o + s Delta o (curvature.vlm_curvature at each: max of Richardson and
  ladder). The flow constant M_{k,v_k} is reported both ways the paper names it:
    B_est         M-hat_k of Sec. 4.2 (eqs. 46-48), along the PREDICTED segment [delta-hat_k; Delta c-hat]: fully a
                  priori, an estimate of eq. 66;
    B_est_actual  M_{k,v_k} along the ACTUAL joint segment [delta_k; Delta c] (eq. 36), as A.4 states it: the same
                  constant as B_known's, a posteriori.

Everything is fresh on this frame, at the 30 x 6 plan of --matched: the clean trajectories, the clean norms of
operator_norms.clean_norms (||J^z_k||, ||J^c_k||, tau_l, sigma; power iteration, estimates from below) on the first
--slack-draws draws, Delta c from contexts at the MATCHED run's batch (so ||Delta c||_F reproduces its x value), T1 on
the matched run's draws, and the curvature terms on the first --slack-draws draws (same z_0, seed 0). A diverged
envelope (inf) is stored as B = null with "diverged": true. make_context_bound joins the measured W2 and paired RMS.

--known-only --no-curvature (a frame bounded by the tube alone, run_context_tube) keeps T1, the clean norms and, per
condition, ||delta-hat_k|| (first_norm), ||J^c_k Delta c|| (forcing) and the measured ||delta_k|| (delta_norm), and
skips M_{k,v_k}: T3_known and B_known are null, for the tube run to fill.

Writes norms.npz, conditions.jsonl (one row per condition, both bounds and their terms, plus the diagnostics
paired_rms_slack and envelope_holds) and <id>.npz (M_flow of both readings). A rerun resumes.
"""

import argparse
import json
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..frame_analysis.apriori import apriori_run, apriori_states, context_tangent, forcing_norms, image_tangent
from ..frame_analysis.clouds import frame_context, image_change
from ..frame_analysis.context import context_change, layers
from ..frame_analysis.curvature import S_GRID, joint_flow_curvature, valid_norm, vlm_curvature
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..frame_analysis.observe import frame_rays
from ..frame_analysis.operator_norms import clean_norms
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from ..perturbations.image_direction import apply_image_direction
from ..robustness_bound.flow_deviation import context_slack, envelope, flow_slack, rms
from ..robustness_bound.transport import N_EXEC, executed
from .run_apriori import unclipped
from .runs import start_run

SEGMENT_LADDER = (0.03, 0.1, 0.3)   # eq. 62's sup at the shifted base points: the plateau of the clean-point ladder


def savez_atomic(path, **arrays):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def finite(x):
    return None if x is None or not np.isfinite(x) else float(x)


def sample_chunks(policy, c, z0, batch):
    """z_0 .. z_N [N+1, draws, chunk, 32] for every row of z0, in chunks of `batch` (c's batch)."""
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        return torch.cat([policy.sample(c, z0[s:s + batch])[0] for s in range(0, len(z0), batch)], 1)


def first_order_rms(policy, c, dc, z):
    """T1: (E ||S delta-hat_N||^2)^(1/2) over the draws of z for the context tangent dc (batch-1 layout)."""
    first = apriori_run(policy, c, dc, z)                           # numpy [N+1, draws, chunk, 7]
    return rms(first[-1][:, :N_EXEC].reshape(first.shape[1], -1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--matched", type=Path, required=True, help="the run_context_shift folder whose plan to bound")
    ap.add_argument("--t1-draws", type=int, default=None, help="draws of T1 (default: the matched run's)")
    ap.add_argument("--slack-draws", type=int, default=16, help="draws of the curvature terms and clean norms")
    ap.add_argument("--batch", type=int, default=16, help="batch of the curvature probes and the slack chains")
    ap.add_argument("--t1-batch", type=int, default=None,
                    help="batch of the known-Delta-c T1 chain (default: the matched run's, whose context it reuses)")
    ap.add_argument("--norm-batch", type=int, default=8, help="batch of the clean power iterations (vjp-heavy)")
    ap.add_argument("--only", nargs="*", default=None, help="run only these condition ids (a timing probe)")
    ap.add_argument("--known-only", action="store_true",
                    help="Theorem 1 with the known Delta c only: skip the estimated-Delta-c reading (about half the cost)")
    ap.add_argument("--s-points", type=int, default=len(S_GRID),
                    help="points of the s grid of the actual-direction constant M_{k,v_k} (known Delta c)")
    ap.add_argument("--no-curvature", action="store_true",
                    help="with --known-only: skip the actual-direction constant M_{k,v_k} (and so T3_known), keeping T1, "
                         "the clean norms, ||delta-hat_k|| and the measured ||delta_k|| (a frame bounded by the tube alone)")
    ap.add_argument("--first", type=int, nargs="*", default=(),
                    help="target indices k to run before the rest (the matched levels of the cross-frame table)")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--frame", default="spatial_t0_step20")
    args = ap.parse_args()
    s_grid = S_GRID if args.s_points == len(S_GRID) else tuple(float(v) for v in np.linspace(0, 1, args.s_points))
    if s_grid != S_GRID and not args.known_only:
        raise SystemExit("--s-points sets the known-Delta-c constant's grid only: use it with --known-only")
    if args.no_curvature and not args.known_only:
        raise SystemExit("--no-curvature needs --known-only")
    matched_run = json.loads((args.matched / "run.json").read_text())
    matched_draws, matched_batch = int(matched_run["draws"]), int(matched_run["batch"])
    t1_draws = args.t1_draws or matched_draws
    t1_batch = args.t1_batch or matched_batch
    if t1_draws > matched_draws or t1_draws % args.batch or t1_draws % t1_batch or args.slack_draws % args.batch \
            or args.slack_draws % args.norm_batch:
        raise SystemExit("--t1-draws must be <= the matched draws; draws must be multiples of the batches")

    exact_numerics()
    start_run(args.out, matched=str(args.matched.resolve()), t1_draws=t1_draws, slack_draws=args.slack_draws,
              batch=args.batch, t1_batch=t1_batch, norm_batch=args.norm_batch, s_grid=list(s_grid),
              checkpoint=args.checkpoint,
              frame=args.frame)
    plan = [p for p in json.loads((args.matched / "targets.json").read_text())["plan"] if not p["control"]]
    measured = {json.loads(line)["id"]: json.loads(line) for line in
                (args.matched / "conditions.jsonl").read_text().splitlines()}
    if args.only is not None:
        plan = [p for p in plan if p["id"] in args.only]
    plan.sort(key=lambda p: p["k"] not in args.first)            # stable: the --first levels, then the plan order
    policy = load_policy(args.checkpoint)
    scene = FrameScene(StudyFrame.load(args.frame))
    clean = scene.render()
    o = policy.observe(scene.batch(clean))
    rays = frame_rays(policy, scene, clean)
    scene.close()
    h = 1.0 / policy.N

    c = frame_context(policy, o, args.batch)                        # the jvp chains and curvature probes
    cm = frame_context(policy, o, matched_batch)                    # Delta c on the matched run's kernel path
    ct = cm if t1_batch == matched_batch else frame_context(policy, o, t1_batch)
    kv_m = layers(cm)
    with torch.no_grad():
        c1 = policy.context(o)
    z0 = policy.noise(matched_draws, 0)[:t1_draws]                  # run_context_shift's z_0, same length drawn
    z = sample_chunks(policy, c, z0, args.batch)
    zs = z[:, : args.slack_draws]

    norms_path = args.out / "norms.npz"
    if norms_path.exists():
        norms = dict(np.load(norms_path))
    else:
        start = time.time()
        cn = frame_context(policy, o, args.norm_batch)
        parts = [clean_norms(policy, cn, zs[:, s:s + args.norm_batch])
                 for s in range(0, args.slack_draws, args.norm_batch)]
        norms = {k: np.concatenate([p[k] for p in parts], -1) for k in parts[0]}
        savez_atomic(norms_path, **norms)
        del cn
        torch.cuda.empty_cache()
        print(f"clean norms ({time.time() - start:.0f} s): ||J^z_k|| median {np.round(np.median(norms['a'], 1), 3).tolist()}"
              f"  ||J^c_k|| median {np.round(np.median(norms['b'], 1), 3).tolist()}  tau median "
              f"{np.round(np.median(norms['tau'], 1), 3).tolist()}  sigma rms {rms(norms['sigma'][:, None]):.4g}",
              flush=True)

    log = args.out / "conditions.jsonl"
    done = set()
    if log.exists():                    # drop a torn last line of a killed run and redo that condition
        good = []
        for line in log.read_text().splitlines():
            try:
                done.add(json.loads(line)["id"])
                good.append(line)
            except (json.JSONDecodeError, KeyError):
                pass
        log.write_text("".join(g + "\n" for g in good))
    # A ray's a-priori pieces at its exact unit direction u, shared by every size where o' - o = level * u: Delta c-hat
    # is linear in Delta o, so T1, the forcing norms and the first-order trajectory are level times their unit value
    # (M^VLM is the same). Only M along the segment depends on the size and is computed per condition.
    at_u = {}
    for cond in plan:
        if cond["id"] in done:
            continue
        start, tick = time.time(), {}
        f = cond["family"]
        o_prime = apply_image_direction(o, rays[f], cond["level"])
        du = image_change(o, o_prime)
        tangent = image_tangent(o, o_prime)

        # the known Delta c, from contexts at the matched batch: ||Delta c||_F must reproduce the matched x value
        cm_prime = frame_context(policy, o_prime, matched_batch)
        dc = tuple(t[:1].contiguous() for t in cm.change(cm_prime))
        dc_fro = context_change(kv_m, layers(cm_prime))["fro"]
        del cm_prime
        ref = measured[cond["id"]]["dc_fro"]
        if abs(dc_fro / ref - 1) > 1e-3:
            raise SystemExit(f"{cond['id']}: ||Delta c||_F {dc_fro:.6g} does not reproduce the matched {ref:.6g}")
        c_prime = frame_context(policy, o_prime, args.batch)
        z_prime = sample_chunks(policy, c_prime, z0[: args.slack_draws], args.batch)       # realized delta_k
        del c_prime
        tick["contexts"] = time.time() - start

        # Theorem 1, known Delta c
        t = time.time()
        t1_known = first_order_rms(policy, ct, dc, z)
        forcing, first_norm = forcing_norms(policy, c, dc, zs)
        realized = (z_prime - zs).flatten(2).double().norm(dim=2).cpu().numpy()         # ||delta_k|| [N+1, draws]
        if args.no_curvature:
            tick["known"] = time.time() - t
            savez_atomic(args.out / f"{cond['id']}.npz", first_norm=first_norm.astype(np.float64),
                         forcing=forcing.astype(np.float64), delta_norm=realized)
            row = {"id": cond["id"], "family": f, "k": cond["k"], "target_dc": cond["target_dc"],
                   "level": cond["level"], "du_norm": du, "dc_fro": dc_fro, "dc_fro_matched": ref,
                   "T1_known": t1_known, "T3_known": None, "B_known": None, "diverged_known": False,
                   "paired_rms_slack": rms(executed((z_prime - zs)[-1].cpu().numpy())),
                   "seconds": {k: round(v, 1) for k, v in tick.items()}}
            with log.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"{cond['id']:<26} ||dc||_F {dc_fro:9.4g}  known: T1 {t1_known:.4g}  (W2 "
                  f"{measured[cond['id']]['w2']:.4g}; {time.time() - start:.0f} s)", flush=True)
            continue
        m_known = joint_flow_curvature(policy, c, zs, z_prime - zs, dc, s_grid=s_grid)
        zero = np.zeros_like(norms["a"])
        known = {"du_norm": 0.0, "h": h, "constants": {"M_flow": m_known, "M_VLM": 0.0}, "dc_hat_norm": dc_fro,
                 "forcing_norm": forcing, "first_order_norm": first_norm, "step_norms": None,
                 "norms": {**norms, "b": zero}}                      # b only ever multiplies eps_c = 0
        t3_known = flow_slack(known)
        r_known = envelope(known)[0]
        tick["known"] = time.time() - t

        if args.known_only:
            savez_atomic(args.out / f"{cond['id']}.npz", M_known=m_known.astype(np.float32),
                         r_known=r_known.astype(np.float64), delta_norm=realized)
            b_known = t1_known + t3_known
            row = {"id": cond["id"], "family": f, "k": cond["k"], "target_dc": cond["target_dc"],
                   "level": cond["level"], "du_norm": du, "dc_fro": dc_fro, "dc_fro_matched": ref,
                   "T1_known": t1_known, "T3_known": finite(t3_known), "B_known": finite(b_known),
                   "diverged_known": not np.isfinite(b_known), "M_known_median": float(np.median(m_known)),
                   "paired_rms_slack": rms(executed((z_prime - zs)[-1].cpu().numpy())),
                   "envelope_holds": bool(np.all(r_known[: len(realized)] + 1e-12 >= realized)),
                   "seconds": {k: round(v, 1) for k, v in tick.items()}}
            with log.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"{cond['id']:<26} ||dc||_F {dc_fro:9.4g}  known: T1 {t1_known:.4g} T3 {t3_known:.3g} "
                  f"B {b_known:.4g}  (W2 {measured[cond['id']]['w2']:.4g}; {time.time() - start:.0f} s)", flush=True)
            continue

        # Theorem 1, estimated Delta c-hat = J_VLM Delta o (eq. 41 as printed)
        t = time.time()
        u = tuple(rays[f][slot] for slot in o.cameras)
        level = cond["level"]
        scaled = unclipped(o, u, level) and float(torch.sqrt(sum(
            ((x - level * d) ** 2).sum() for x, d in zip(tangent, u, strict=True)))) <= 2e-5

        def pieces(direction):
            """Delta c-hat, its norm, the clean-point M^VLM, T1, forcing, first-order norms and states for an image
            tangent."""
            dch = context_tangent(policy, o, direction)
            n = float(torch.sqrt(sum((x.double() ** 2).sum() for x in direction)))
            vlm = vlm_curvature(policy, o, tuple(x / n for x in direction), c1)
            fo, fn = forcing_norms(policy, c, dch, zs)
            return {"dc_hat": dch, "dc_hat_fro": valid_norm(c1, dch), "M_VLM": max(vlm["M_VLM"], vlm["M_VLM_max"]),
                    "T1": first_order_rms(policy, c, dch, z), "forcing": fo, "first": fn,
                    "states": apriori_states(policy, c, dch, zs)}

        def vlm_on_segment(tangent, du):
            """eq. 62: the backbone's curvature along v_o at o + s Delta o for s in S_GRID[1:] (s = 0 is the clean
            point's, from `pieces`), on a shorter ladder: the list of values, for the max."""
            v_o = tuple(x / du for x in tangent)
            vals = []
            for s_ in S_GRID[1:]:
                slots = list(o.images)
                for slot, dx in zip(o.cameras, tangent, strict=True):
                    slots[slot] = o.images[slot] + s_ * dx
                r = vlm_curvature(policy, replace(o, images=tuple(slots)), v_o, c1, eps_ladder=SEGMENT_LADDER)
                vals.append(max(r["M_VLM"], r["M_VLM_max"]))
            return vals

        if scaled:
            if f not in at_u:
                at_u[f] = pieces(u)
            p, L = at_u[f], level
            dc_hat = tuple(L * x for x in p["dc_hat"])
            dc_hat_fro, m_vlm0, t1_est = L * p["dc_hat_fro"], p["M_VLM"], L * p["T1"]
            forcing_hat, first_hat, states_hat = L * p["forcing"], L * p["first"], L * p["states"]
        else:
            p = pieces(tangent)
            dc_hat, dc_hat_fro, m_vlm0, t1_est = p["dc_hat"], p["dc_hat_fro"], p["M_VLM"], p["T1"]
            forcing_hat, first_hat, states_hat = p["forcing"], p["first"], p["states"]
        m_vlm_segment = vlm_on_segment(tangent, du)
        m_vlm = max([m_vlm0, *m_vlm_segment])
        m_est = joint_flow_curvature(policy, c, zs, states_hat, dc_hat)
        est = {"du_norm": du, "h": h, "constants": {"M_flow": m_est, "M_VLM": m_vlm}, "dc_hat_norm": dc_hat_fro,
               "forcing_norm": forcing_hat, "first_order_norm": first_hat, "step_norms": None, "norms": norms}
        t2_est, t3_est = context_slack(est), flow_slack(est)
        t3_actual = flow_slack({**est, "constants": {"M_flow": m_known, "M_VLM": m_vlm}})    # A.4 read literally
        tick["estimated"] = time.time() - t

        savez_atomic(args.out / f"{cond['id']}.npz", M_known=m_known.astype(np.float32),
                     M_est=m_est.astype(np.float32), r_known=r_known.astype(np.float64), delta_norm=realized)
        b_known, b_est, b_actual = t1_known + t3_known, t1_est + t2_est + t3_est, t1_est + t2_est + t3_actual
        row = {"id": cond["id"], "family": f, "k": cond["k"], "target_dc": cond["target_dc"], "level": cond["level"],
               "du_norm": du, "scaled": scaled, "dc_fro": dc_fro, "dc_fro_matched": ref, "dc_hat_fro": dc_hat_fro,
               "M_VLM": m_vlm, "M_VLM_clean": m_vlm0, "M_VLM_segment": m_vlm_segment,
               "T1_known": t1_known, "T3_known": finite(t3_known), "B_known": finite(b_known),
               "diverged_known": not np.isfinite(b_known),
               "T1_est": t1_est, "T2_est": t2_est, "T3_est": finite(t3_est), "B_est": finite(b_est),
               "diverged_est": not np.isfinite(b_est),
               "T3_est_actual": finite(t3_actual), "B_est_actual": finite(b_actual),
               "diverged_est_actual": not np.isfinite(b_actual),
               "M_hat_below_M": float(np.mean(m_est < m_known)),
               "M_known_median": float(np.median(m_known)), "M_est_median": float(np.median(m_est)),
               "paired_rms_slack": rms(executed((z_prime - zs)[-1].cpu().numpy())),
               "envelope_holds": bool(np.all(r_known[: len(realized)] + 1e-12 >= realized)),
               "seconds": {k: round(v, 1) for k, v in tick.items()}}
        with log.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"{cond['id']:<26} ||dc||_F {dc_fro:9.4g}  known: T1 {t1_known:.4g} T3 {t3_known:.3g} B {b_known:.4g}  "
              f"est: T1 {t1_est:.4g} T2 {t2_est:.3g} T3 {t3_est:.3g} B {b_est:.4g}  "
              f"(W2 {measured[cond['id']]['w2']:.4g}; {time.time() - start:.0f} s {row['seconds']})", flush=True)


if __name__ == "__main__":
    main()
