"""run_context_shift + run_context_bound -> the Theorem-1-vs-||Delta c||_F figure and the bound/RMS tables (CPU).

    python -m vla_flow_robustness.scripts.make_context_bound \
        --frame spatial_t0_step20=results/pi05_libero_finetuned/spatial_t0_step20 \
        --frame object_t2_step25=results/pi05_libero_finetuned/object_t2_step25 ... \
        --figure-frame spatial_t0_step20 --fig figures/pi05_libero_finetuned/spatial_t0_step20 \
        --table tables/pi05_libero_finetuned

Each --frame NAME=DIR reads DIR/context_shift (measured W2 and paired RMS) and DIR/context_bound (Theorem 1 with the
context change known, and estimated), joined by condition id; a frame sampled at only a few levels (run_context_shift
--at) uses DIR/context_shift_levels and DIR/context_bound_levels instead when those exist.

The figure (context_bound.{pdf,png}) is drawn for --figure-frame. The table (context_bound_ratios.{md,tex,csv}) gives,
per frame and matched ||Delta c||_F level, Theorem 1 (known Delta c) over the paired RMS, as the median over the six
families with the worst family's value, split into its linear term T1 / RMS and its nonlinear remainder T3 / RMS,
which says why a loose bound is loose. The estimated-Delta-c reading (B_est) is not tabulated.

T3's curvature constant is by default the TUBE's (--curvature tube, run_context_tube: Theorem 1 of the paper), the
sup over the tube around the first-order prediction delta-hat_k, so nothing the bound reads has passed a perturbed
state through the flow. --curvature realized reads run_context_bound's actual-direction constant instead (a
posteriori, the best case). The outputs that depend on the constant go to <--fig>/<CURVATURE_DIRS[curvature]> and
<--table>/<...> under the same names; the per-step figures, which draw every estimate, stay in --fig.

context_bound_comparison.pdf compares the curvature estimates, and the per-step figures
context_bound_flow_steps_<level>.pdf draw ||delta-hat_k|| + r_k >= ||delta_k|| under each. Every estimate goes through
the SAME recursion, Theorem 1's (tube_slack): the linear part delta-hat_k exact, only the error radius through
||J^z_k||_op,

    r_0 = 0,  r_{k+1} = ||J^z_k|| r_k + (h/2) M_k,  T3 = (h/2) (E (sum_l tau_l M_l)^2)^(1/2),

with R_k = ||delta-hat_k|| + r_k >= ||d|| over the tube and M_k one of (curvature_estimates)

    Theorem 1                           M-bar_k, the tube search (run_context_tube)
    actual direction curvature          M_{k,v_k} (||delta_k||^2 + ||Delta c||^2) (run_context_bound): the oracle, the
                                        only estimate that reads the perturbed flow
    worst-case delta_k curvature        A_k + 2 B_k R_k + C_k R_k^2 (run_context_worst_delta)
    worst direction curvature           M_ball,k (R_k^2 + ||Delta c||^2) (--ball, per-step max over its draws)

on the tube run's draws. A_k = sup_s ||H_cc[Delta c, Delta c]||, B_k = ||Delta c|| ||H_zc[., Delta c-hat]||_op (its
per-step max over the draws it was run on), C_k = ||H_zz||_op; context_curvature_blocks.{md,csv} gives each block's
share of E sum_l tau_l M_l. A strict bound over the tube needs B_k and C_k as sups over its evaluation points
x_k + s w; the run takes B at s = 0 and C at (z_k, c), both power iterations from below and B a per-step max over 4 of
the 16 draws, and M_ball is at the clean point too: lower estimates, so the cost of the worst cases is if anything
understated.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ..plotting import context_bound
from ..robustness_bound.transport import paired_rms
from .make_context_shift import PLOT_LEVELS, plotted, sig3

# spatial_t0_step20's grid points near 1, 10, 100 and 1000 (the context_shift_points table's x values)
LEVELS = (1.0866655248350665, 11.808419628650704, 91.25863501250369, 991.6761)


def frame_targets(folder):
    """A frame's matched ||Delta c||_F grid, run_context_shift's targets: log-spaced from --dc-min to the largest
    value every family reaches, so it differs between frames."""
    shift = folder / "context_shift_levels" if (folder / "context_shift_levels").exists() else folder / "context_shift"
    targets = json.loads((shift / "targets.json").read_text())["targets"]
    return [targets[k] for k in sorted(PLOT_LEVELS) if k < len(targets)]      # the levels the figures draw


def snap(levels, targets):
    """Each of `levels` (spatial_t0_step20's grid values) moved to the nearest, in log, of a frame's own `targets`:
    the same place on another frame's grid, and a no-op on spatial_t0_step20's."""
    t = np.asarray(targets, dtype=np.float64)
    return tuple(dict.fromkeys(float(t[np.argmin(np.abs(np.log(t / lv)))]) for lv in levels))


PREDICTED_RUN = "context_curvature_5pt"    # run_context_curvature --draws 16 --s-points 5: the default constant
# every output that depends on T3's curvature constant goes to the subfolder of the estimate it used, under the same
# name in both; what does not depend on it, or compares the estimates, stays in --fig / --table themselves
CURVATURE_DIRS = {"predicted": "approximate_directional_curvature", "realized": "realized_directional_curvature",
                  "tube": "directional_tube"}
TUBE_RUN = "context_tube"                   # run_context_tube: the tube curvature of draft 21's Theorem 1


def use_predicted_curvature(rows, folder, run=PREDICTED_RUN):
    """Rows with T3_known / B_known / diverged_known replaced by run_context_curvature's T3 / B / diverged (None
    where it has not reached the condition)."""
    path = folder / run / "conditions.jsonl"
    curv = {}
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            curv[json.loads(line)["id"]] = json.loads(line)
        except json.JSONDecodeError:
            pass
    for r in rows:
        c = curv.get(r["id"])
        r.update({"T3_known": None if c is None else c["T3"], "B_known": None if c is None else c["B"],
                  "diverged_known": bool(c and c["diverged"]),
                  "curvature_source": run})        # never run_context_bound's realized (true delta_k) constant
    return rows


def rows_of(folder, every=False):
    """(rows, unpaired): the measured and the bound of each condition on PLOT_LEVELS (`every`: on all the levels)."""
    shift = folder / "context_shift_levels" if (folder / "context_shift_levels").exists() else folder / "context_shift"
    bound = folder / "context_bound_levels" if (folder / "context_bound_levels").exists() else folder / "context_bound"
    measured = {json.loads(line)["id"]: json.loads(line) for line in
                (shift / "conditions.jsonl").read_text().splitlines()}
    n = int(json.loads((bound / "run.json").read_text())["t1_draws"])
    clean = np.load(shift / "clouds" / "clean.npz")["a"][:n]
    out = []
    bounds = [json.loads(line) for line in (bound / "conditions.jsonl").read_text().splitlines()]
    for b in bounds if every else plotted(bounds):
        m = measured[b["id"]]
        # T1 is estimated on the first n draws, so its ratio is to the paired RMS on those same draws
        rms_n = paired_rms(clean, np.load(shift / "clouds" / f"{b['id']}.npz")["a"][:n])
        out.append({**b, "family": f"ray_{b['family']}", "w2": m["w2"], "paired_rms": m["paired_rms"],
                    "paired_rms_t1": rms_n, "dc_fro": m["dc_fro"]})
    unpaired = json.loads((shift / "summary.json").read_text()).get("clean_vs_clean_unpaired_w2")
    return out, unpaired


def ball_constant(ball, state_block=None):
    """The worst-case constant per step, [N]: M_ball maxed over its draws. Both it and ||H_zz||_op are power iterations
    from below, and on the same states sup over all directions >= sup over the state block, so where
    run_context_worst_delta's C is on the ball's draws the elementwise max of the two is the better lower estimate."""
    m = np.load(ball)["M_ball"].astype(np.float64)
    if state_block is not None and state_block.exists():
        C = np.load(state_block)["C"].astype(np.float64)
        if C.shape == m.shape:
            m = np.maximum(m, C)
    return m.max(1)


# the ratio table's levels and the finer run's --first ones (k = 14, 17, 20, 22, 23 of spatial_t0_step20's grid)
CHECK_LEVELS = (1.0866655248350665, 11.808419628650704, 32.82710463003262, 91.25863501250369, 180.4269,
                253.69676826889005, 991.6761, 1394.3877, 1960.6373)     # and the top two, where they part ways


def write_curvature_check(folder, out, predicted_run=PREDICTED_RUN, fine_run="context_curvature"):
    """context_curvature_check.{md,csv}: at each CHECK_LEVELS point, T3 with the curvature along the predicted segment over
    T3 with the realized one (the same 16 draws and 5 s-points), and the finer run (64 draws, 9 s-points, where it
    reached the point) over the default, as median (max) over the families; the evidence that the predicted segment
    loses nothing."""
    def rows_in(path):
        out = {}
        for line in path.read_text().splitlines() if path.exists() else []:
            try:
                out[json.loads(line)["id"]] = json.loads(line)
            except json.JSONDecodeError:
                pass
        return out

    real = rows_in(folder / "context_bound" / "conditions.jsonl")
    pred = rows_in(folder / predicted_run / "conditions.jsonl")
    fine = rows_in(folder / fine_run / "conditions.jsonl")
    md = ["| ‖Δc‖_F | T3 predicted / realized (16 draws, 5 s-points) | T3 at 64 draws, 9 s-points / at 16, 5 | "
          "families |", "|---|---|---|---|"]
    csv = ["level,pred_over_real_median,pred_over_real_max,pred_over_real_min,fine_over_default_median,"
           "fine_over_default_max,fine_over_default_min,families,families_fine"]
    for lv in CHECK_LEVELS:
        ids = [i for i, r in pred.items() if abs(np.log(r["dc_fro"] / lv)) < 0.05 and r["T3"] and real[i]["T3_known"]]
        a = [pred[i]["T3"] / real[i]["T3_known"] for i in ids]
        b = [fine[i]["T3"] / pred[i]["T3"] for i in ids if i in fine and fine[i]["T3"]]

        def cell(v):
            return f"{np.median(v):.4f} ({min(v):.4f} to {max(v):.4f})" if v else "--"
        md.append(f"| {lv:.3g} | {cell(a)} | {cell(b)} | {len(a)} |")
        csv.append(f"{lv:.6g}," + ",".join(f"{f(v):.6g}" if v else "" for v in (a, b) for f in (np.median, max, min))
                   + f",{len(a)},{len(b)}")
    md += ["", "Ratios of Theorem 1's nonlinear term T3 on spatial_t0_step20: the curvature constant along the "
           "first-order predicted segment [delta-hat_k; Delta c] over the one along the realized segment "
           "[delta_k; Delta c] (the same draws and s-grid), and the predicted one on 4x the draws and a 2x finer "
           "s-grid over the default. Median (min to max) over the image families at each matched ||Delta c||_F."]
    (out / "context_curvature_check.md").write_text("\n".join(md) + "\n")
    (out / "context_curvature_check.csv").write_text("\n".join(csv) + "\n")
    return md


WORST_DELTA_RUN = "context_worst_delta"


def tube_slack(a, tau, first, h, constant):
    """Theorem 1's recursion (eqs. 40-41), the one form every curvature estimate is drawn in: from r_0 = 0,

        M_k = constant(k, R_k),  R_k = ||delta-hat_k|| + r_k,  r_{k+1} = ||J^z_k||_op r_k + (h/2) M_k,
        T3 = (h/2) (E (sum_l tau_l M_l)^2)^(1/2),

    R_k bounding ||d|| over the tube ||d - delta-hat_k|| <= r_k. a = ||J^z_k||_op, tau = ||S T_{N,l+1}||_op [N, draws]
    and first = ||delta-hat_k|| [N+1, draws] are clean-side; `constant` maps (k, R_k [draws]) to M_k, the estimate's
    value of sup ||grad^2 u(x_k + s w)[w, w]|| over the tube. The linear part delta-hat_k is carried exactly and only
    r_k goes through ||J^z_k||, so ||delta_k|| <= ||delta-hat_k|| + r_k is the per-step bound. Returns (T3,
    r [N+1, draws], M [N, draws]); a diverged recursion gives inf."""
    r, m = [np.zeros(first.shape[1])], []
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(len(a)):
            m.append(np.broadcast_to(constant(k, first[k] + r[-1]), r[-1].shape))
            r.append(a[k] * r[-1] + h / 2 * m[-1])                                            # eq. 40
        m = np.array(m)
        t3 = float(h / 2 * np.sqrt(np.mean(np.sum(tau * m, axis=0) ** 2)))                   # eq. 41
    return t3, np.array(r), m


def block_slack(a, tau, first, A, B, C, h):
    """(T3, r, shares) of the worst case over delta_k by blocks, in tube_slack's recursion: with ||d|| <= R_k over the
    tube, ||grad^2 u[w, w]|| <= ||H_cc[Delta c, Delta c]|| + 2 ||Delta c|| ||H_zc[., Delta c-hat]||_op ||d||
    + ||H_zz||_op ||d||^2 <= A_k + 2 B_k R_k + C_k R_k^2 (A, C [N, draws], B may be [N, 1]); shares [3] is each
    block's part of E sum_l tau_l M_l, the draw mean of the sum inside T3."""
    t3, r, _ = tube_slack(a, tau, first, h, lambda k, R: A[k] + 2 * B[k] * R + C[k] * R**2)
    R = first[:-1] + r[:-1]
    with np.errstate(over="ignore", invalid="ignore"):
        parts = np.stack([tau * A, tau * 2 * B * R, tau * C * R**2])                         # [3, N, draws]
        shares = parts.sum(1).mean(1) / parts.sum(1).mean(1).sum()
    return t3, r, shares


def clean_side(folder, cid, predicted_run=PREDICTED_RUN, draws=None):
    """tube_slack's clean-side inputs on the first `draws` draws: (||J^z_k||_op, tau_l, ||delta-hat_k||,
    ||Delta c||_F, h), from the clean trajectory and the known Delta c alone: run_context_curvature's where the frame
    has that run (spatial_t0_step20), else run_context_bound --no-curvature's (the same norms and forcing_norms on the
    same draws)."""
    pred = folder / predicted_run
    if not (pred / f"{cid}.npz").exists():
        pred = folder / "context_bound"
    norms = np.load(pred / "norms.npz")
    a, tau = (norms[key].astype(np.float64)[:, :draws] for key in ("a", "tau"))
    first = np.load(pred / f"{cid}.npz")["first_norm"].astype(np.float64)[:, :draws]
    rho = next(json.loads(line)["dc_fro"] for line in (pred / "conditions.jsonl").read_text().splitlines()
               if json.loads(line)["id"] == cid)
    return a, tau, first, rho, 1.0 / len(a)


def curvature_estimates(folder, cid, ball, predicted_run=PREDICTED_RUN, worst_run=WORST_DELTA_RUN,
                        tube_run=TUBE_RUN, actual_run="context_bound"):
    """Theorem 1 for one condition under each curvature estimate, all in tube_slack's recursion on the tube run's
    draws, so they compare draw by draw:

        "tube"             M-bar_k, run_context_tube's search over the tube (Theorem 1 itself)
        "realized"         M_{k,v_k} (||delta_k||^2 + ||Delta c||^2), run_context_bound's actual direction: the one
                           estimate that reads the perturbed flow (delta_k), an oracle best case, never a certificate
        "worst_delta"      A_k + 2 B_k R_k + C_k R_k^2, run_context_worst_delta's blocks (block_slack)
        "worst_direction"  M_ball,k (R_k^2 + ||Delta c||^2), `ball`'s per-step worst direction (ball_constant)

    -> (T3, r [N+1, draws]) each (None where its run has not reached the condition), with "first" (||delta-hat_k||)
    and "shares" (the blocks'). None where the tube run has not reached the condition. The tube run's own radii must
    come out of the same recursion."""
    path = folder / tube_run / f"{cid}.npz"
    if not path.exists():
        return None
    tube = np.load(path)
    n = tube["M_bar"].shape[1]
    a, tau, first, rho, h = clean_side(folder, cid, predicted_run, n)
    out = {"first": first, "worst_delta": None, "shares": None}
    out["tube"] = tube_slack(a, tau, first, h, lambda k, R: tube["M_bar"][k])[:2]
    if not np.allclose(out["tube"][1], tube["r"], rtol=1e-9, atol=0, equal_nan=True):
        raise SystemExit(f"{cid}: the tube run's radii do not follow tube_slack's recursion")
    real = np.load(folder / actual_run / f"{cid}.npz")          # the actual-direction constant's run
    out["realized"] = None
    if "M_real" in tube:            # the fixed-grid run's own check: the measured delta_k on its draws and s grid
        m_act = tube["M_real"].astype(np.float64)
        out["realized"] = tube_slack(a, tau, first, h, lambda k, R: m_act[k])[:2]
    elif "M_known" in real:                                # not on a frame run with --no-curvature
        m_act = real["M_known"].astype(np.float64)[:, :n] * (real["delta_norm"][:-1, :n] ** 2 + rho**2)
        out["realized"] = tube_slack(a, tau, first, h, lambda k, R: m_act[k])[:2]
    wd, c_path = folder / worst_run / f"{cid}.npz", folder / worst_run / "C.npz"
    if wd.exists() and c_path.exists():
        blocks = np.load(wd)
        A, B = blocks["A"].astype(np.float64)[:, :n], blocks["B"].astype(np.float64).max(1, keepdims=True)
        t3, r, out["shares"] = block_slack(a, tau, first, A, B, np.load(c_path)["C"].astype(np.float64)[:, :n], h)
        out["worst_delta"] = (t3, r)
    out["worst_direction"] = None
    if ball is not None and Path(ball).exists():
        m_ball = ball_constant(ball, c_path if "context_ball" in str(ball) else None)   # [N]: one per step
        out["worst_direction"] = tube_slack(a, tau, first, h, lambda k, R: m_ball[k] * (R**2 + rho**2))[:2]
    return out


def use_estimates(rows, folder, ball, predicted_run=PREDICTED_RUN, worst_run=WORST_DELTA_RUN, tube_run=TUBE_RUN,
                  actual_run="context_bound"):
    """Rows with B_realized, B_worst_delta (and T3_worst_delta, block_shares) and B_worst, each with its diverged_
    flag: T1 + curvature_estimates' T3 (None where not computed)."""
    if (folder / worst_run / "run.json").exists():
        made_with = Path(json.loads((folder / worst_run / "run.json").read_text())["predicted"])
        if made_with != (folder / predicted_run).resolve():
            raise SystemExit(f"{folder / worst_run} was run against {made_with}, not {(folder / predicted_run).resolve()}")
    for row in rows:
        est = curvature_estimates(folder, row["id"], ball, predicted_run, worst_run, tube_run, actual_run)
        for key, name in (("realized", "realized"), ("worst_delta", "worst_delta"), ("worst_direction", "worst")):
            t3 = None if est is None or est[key] is None else est[key][0]
            b = None if t3 is None else row["T1_known"] + t3
            row[f"B_{name}"] = b if b is not None and np.isfinite(b) else None
            row[f"diverged_{name}"] = b is not None and not np.isfinite(b)
        t3 = None if est is None or est["worst_delta"] is None else est["worst_delta"][0]
        row["T3_worst_delta"] = t3 if t3 is not None and np.isfinite(t3) else None
        sh = None if est is None else est["shares"]
        row["block_shares"] = sh.tolist() if sh is not None and np.all(np.isfinite(sh)) else None
    return rows


def write_block_table(rows, out, levels=CHECK_LEVELS):
    """context_curvature_blocks.{md,csv}: at each CHECK_LEVELS point, T3 worst case over delta_k over Theorem 1's (the
    tube's), and each block's share of E sum_l tau_l (.), median (min to max) over the families; a
    diverged worst-case envelope counts, as an infinite ratio."""
    md = ["| ‖Δc‖_F | T3 worst case over δ_k / Theorem 1 | sup_s ‖H_cc[Δc, Δc]‖ share | 2 R ‖Δc‖ ‖H_zc[·, Δĉ]‖_op share"
          " | R² ‖H_zz‖_op share | families |", "|---|---|---|---|---|---|"]
    csv = ["level,ratio_median,ratio_min,ratio_max," + ",".join(f"share_{b}_{s}" for b in ("cc", "zc", "zz")
                                                                for s in ("median", "min", "max")) + ",families,diverged"]

    def span(v):
        return f"{np.median(v):.3g} ({np.min(v):.3g} to {np.max(v):.3g})"
    for lv in levels:
        at = [r for r in rows if abs(np.log(r["dc_fro"] / lv)) < 0.05 and r.get("T3_known")
              and (r.get("T3_worst_delta") is not None or r.get("diverged_worst_delta"))]
        if not at:
            md.append(f"| {lv:.3g} | -- | -- | -- | -- | 0 |")
            continue
        ratio = [np.inf if r.get("diverged_worst_delta") else r["T3_worst_delta"] / r["T3_known"] for r in at]
        sh = np.array([r["block_shares"] for r in at if r.get("block_shares") is not None]).reshape(-1, 3)
        dead = sum(bool(r.get("diverged_worst_delta")) for r in at)
        shares = [span(sh[:, i]) if len(sh) else "--" for i in range(3)]
        md.append(f"| {lv:.3g} | {span(ratio)} | " + " | ".join(shares)
                  + f" | {len(at)}" + (f" ({dead} diverged)" if dead else "") + " |")
        csv.append(f"{lv:.6g},{np.median(ratio):.6g},{np.min(ratio):.6g},{np.max(ratio):.6g},"
                   + ",".join(f"{f(sh[:, i]):.6g}" if len(sh) else "" for i in range(3)
                              for f in (np.median, np.min, np.max)) + f",{len(at)},{dead}")
    md += ["", "Theorem 1's T3 with the tube curvature bounded by blocks, sup_s ‖H_cc[Δc, Δc]‖ directional in the "
           "known Δc and the flow-state deviation worst case through the operator norms of H_zc[·, Δĉ] and H_zz at "
           "R_k = ‖δ̂_k‖ + r_k ≥ ‖d‖ over the tube (the same recursion as the tube), over Theorem 1's T3; and each "
           "block's share of E Σ_l τ_l(·), the draw mean of T3's inner sum (the column medians need not sum to 1). "
           "Median (min to max) over the image families at each matched ‖Δc‖_F. B and C are evaluated at the clean "
           "point (s = 0), A on the context segment at the clean state; B, C are power iterations from below and B a "
           "per-step max over 4 of the 16 draws: lower estimates of the worst case over δ_k, not certified sups."]
    (out / "context_curvature_blocks.md").write_text("\n".join(md) + "\n")
    (out / "context_curvature_blocks.csv").write_text("\n".join(csv) + "\n")
    return md


FLOW_LEVELS = (11.808419628650704, 91.25863501250369, 253.69676826889005)     # the per-step figures' ||Delta c||_F


def flow_step_curves(folder, cid, ball, predicted_run=PREDICTED_RUN, worst_run=WORST_DELTA_RUN, tube_run=TUBE_RUN,
                     actual_run="context_bound"):
    """Per flow step k = 0..N, the RMS over draws of the measured full-state ||delta_k|| (run_context_bound, 16 draws)
    and of Theorem 1's per-step bound ||delta-hat_k|| + r_k >= ||delta_k|| under each curvature estimate of
    curvature_estimates (on the tube run's draws): {"measured", "tube", "realized", "worst_delta", "worst_direction"}
    -> [N+1] (inf where the recursion diverged, None where not run)."""
    def rms(x):
        with np.errstate(over="ignore", invalid="ignore"):
            return np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2, axis=1))

    out = {"measured": rms(np.load(folder / "context_bound" / f"{cid}.npz")["delta_norm"])}
    est = curvature_estimates(folder, cid, ball, predicted_run, worst_run, tube_run, actual_run)
    for key in ("tube", "realized", "worst_delta", "worst_direction"):
        out[key] = None if est is None or est[key] is None else rms(est["first"] + est[key][1])
    return out


POINT_COLUMNS = (         # (row key, diverged key, markdown label, TeX label) of context_bound_points, in order
    ("w2", None, "measured W2", r"Meas.~$W_2$"),
    ("T1_known", None, "T1", r"$T_1$"),
    ("B_known", "diverged_known", "Theorem 1 (Tube Estimate)", r"Thm.~1 (tube)"),
    ("B_realized", "diverged_realized", "actual direction (oracle)", r"Actual dir."),
    ("B_worst_delta", "diverged_worst_delta", "unrestricted state direction", r"Unrestr.~state"),
    ("B_worst", "diverged_worst", "unrestricted joint direction", r"Unrestr.~joint"),
)


def write_points_table(rows, out, families=None):
    """context_bound_points.{md,tex,csv}: every point of the context_bound figures, a block per family in panel
    order and a row per matched ||Delta c||_F: the measured W2, T1 and Theorem 1's B under each curvature estimate the
    frame has (a column no row has is left out), in action units. The TeX is a longtable (it runs over pages; it
    needs \\usepackage{longtable}) laid out as context_shift_matched."""
    from ..plotting.style import MAIN_SCALE, PANEL_TITLE
    families = families or MAIN_SCALE
    cols = [c for c in POINT_COLUMNS if any(r.get(c[0]) is not None or (c[1] and r.get(c[1])) for r in rows)]

    def fmt(r, key, dead, tex):
        if dead and r.get(dead):
            return "--"                                        # diverged
        v = r.get(key)
        if v is None:
            return ""                                          # not computed
        if abs(v) < 1e4:
            return sig3(v)
        e = int(np.floor(np.log10(abs(v))))
        return rf"${v / 10**e:.2f}\times10^{{{e}}}$" if tex else f"{v:.2e}"

    n = 1 + len(cols)
    md = ["| family | ‖Δc‖_F | " + " | ".join(c[2] for c in cols) + " |", "|---" * (n + 1) + "|"]
    head = [r"    $\|\Delta c\|_F$"] + [f"    & {c[3]}" for c in cols]
    head[-1] += r" \\"
    tex = [r"\begin{longtable}{@{}" + "r" * n + "@{}}", r"    \toprule"] + head + [r"    \midrule", r"    \endhead",
                                                                               r"    \bottomrule", r"    \endfoot", ""]
    csv = ["family,dc_fro," + ",".join(c[0] for c in cols)]
    shown = [f for f in families if any(r["family"] == f for r in rows)]
    for i, f in enumerate(shown):
        rs = sorted((r for r in rows if r["family"] == f), key=lambda r: r["dc_fro"])
        cells = [[sig3(r["dc_fro"])] + [fmt(r, c[0], c[1], True) for c in cols] for r in rs]
        width = [max(len(row[j]) for row in cells) for j in range(n)]
        name = PANEL_TITLE[f][:1].upper() + PANEL_TITLE[f][1:]
        tex += [rf"    \multicolumn{{{n}}}{{@{{}}l}}{{\textbf{{{name}}}}} \\", r"    \addlinespace[3pt]"]
        tex += ["    " + " & ".join(row[j].rjust(width[j]) if j == 0 else row[j].ljust(width[j]) for j in range(n))
                + r" \\" for row in cells]
        if i < len(shown) - 1:
            tex += [r"    \midrule", ""]
        md += [f"| **{name}** |" + " |" * n]
        md += ["| | " + sig3(r["dc_fro"]) + " | " + " | ".join(fmt(r, c[0], c[1], False) for c in cols) + " |"
               for r in rs]
        csv += [f"{f.removeprefix('ray_')},{r['dc_fro']:.6g}," + ",".join(
            "inf" if c[1] and r.get(c[1]) else "" if r.get(c[0]) is None else f"{r[c[0]]:.6g}" for c in cols)
            for r in rs]
    tex += [r"\end{longtable}"]
    note = ("Every point of the context_bound figures, in action units: the measured W2(P, Q) (the shared-noise "
            "paired RMS equals it here), Theorem 1's linear term T1 and its bound B = T1 + T3 under each curvature "
            "estimate, all in the same recursion. -- marks a recursion that diverged.")
    md += ["", note]
    (out / "context_bound_points.md").write_text("\n".join(md) + "\n")
    (out / "context_bound_points.tex").write_text("\n".join(tex + ["% " + note]) + "\n")
    (out / "context_bound_points.csv").write_text("\n".join(csv) + "\n")


def stat(at, fn):
    """(median, max) over the rows `at` of fn(row), ignoring None and non-finite values (a diverged envelope)."""
    v = [fn(r) for r in at]
    v = [x for x in v if x is not None and np.isfinite(x)]
    return (float(np.median(v)), float(np.max(v))) if v else (float("nan"), float("nan"))


def over_rms(key):
    return lambda r: None if r.get(key) is None else r[key] / r["paired_rms_t1"]


RATIOS = {"B": "B_known", "T1": "T1_known", "T3": "T3_known"}


def ratio_table(frames, levels=None):
    """[(frame, level, families, stats)] with stats the median and max over families of every ratio to the paired
    RMS, at `levels` {frame: levels} (default LEVELS)."""
    table = []
    for name, rows in frames.items():
        for lv in (levels or {}).get(name, LEVELS):
            at = [r for r in rows if abs(np.log(r["target_dc"] / lv)) < 0.05]
            if at:
                have = sum(r.get("B_known") is not None or r.get("diverged_known") for r in at)
                table.append((name, lv, len(at), {k: stat(at, over_rms(key)) for k, key in RATIOS.items()}, have))
    return table


def fmt(pair):
    med, mx = pair
    return f"{sig3(med)} ({sig3(mx)})" if np.isfinite(med) else "--"


def write_ratio_table(table, out, suffix=""):
    head = ["frame", "‖Δc‖_F", "Theorem 1 B/RMS", "T1/RMS", "T3/RMS"]
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    tex = [r"\begin{tabular}{l r rrr}", r"\toprule",
           r"frame & $\|\Delta c\|_F$ & $B / \mathrm{RMS}$ & $T_1 / \mathrm{RMS}$ & $T_3 / \mathrm{RMS}$ \\",
           r"\midrule"]
    csv = ["frame,level,families,computed," + ",".join(f"{k}_{s}" for k in table[0][3] for s in ("median", "max"))]
    for name, lv, n, st, have in table:
        cells = [fmt(st[k]) for k in RATIOS]
        level = f"{lv:.3g}" + ("" if have == n else f" ({have}/{n} families)")       # a partial run says so
        md.append(f"| {name} | {level} | " + " | ".join(cells) + " |")
        tex.append(f"{name.replace('_', chr(92) + '_')} & {level} & " + " & ".join(cells) + r" \\")
        csv.append(f"{name},{lv:.6g},{n},{have}," + ",".join(f"{v:.6g}" for k in st for v in st[k]))
    tex += [r"\bottomrule", r"\end{tabular}"]
    note = ("Every entry is a ratio to the shared-noise paired RMS (= the measured W2) on the draws T1 is estimated on, "
            "as the median over the six image families with the largest family value in parentheses. Theorem 1 with "
            "the context change known: B = T1 + T3, T1 the linear term and T3 the nonlinear remainder. '--' marks a "
            "diverged envelope, or a point not yet computed.")
    md += ["", note]
    (out / f"context_bound_ratios{suffix}.md").write_text("\n".join(md) + "\n")
    (out / f"context_bound_ratios{suffix}.tex").write_text("\n".join(tex + ["% " + note]) + "\n")
    (out / f"context_bound_ratios{suffix}.csv").write_text("\n".join(csv) + "\n")
    return md


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame", action="append", required=True, help="NAME=DIR, repeatable")
    ap.add_argument("--figure-frame", default="spatial_t0_step20")
    ap.add_argument("--fig", type=Path, required=True)
    ap.add_argument("--table", type=Path, required=True)
    ap.add_argument("--ball", type=Path, default=None,
                    help="M_ball of the figure frame (default: its direction_gap/ball.npz); none: no worst-case figure")
    ap.add_argument("--curvature", choices=("predicted", "realized", "tube"), default="tube",
                    help="T3's curvature constant: along the predicted segment (run_context_curvature, the default: "
                         "nothing perturbed goes through the flow), the realized one (run_context_bound, a "
                         "posteriori, the best case), or the sup over the tube around the prediction "
                         "(run_context_tube, draft 21's Theorem 1)")
    ap.add_argument("--tube-run", default=TUBE_RUN, help="the run_context_tube folder of the frame")
    ap.add_argument("--actual-run", default="context_bound",
                    help="the run_context_bound folder whose actual-direction constant the comparison draws")
    ap.add_argument("--predicted-run", default=PREDICTED_RUN, help="the run_context_curvature folder of the frame")
    ap.add_argument("--worst-delta-run", default=WORST_DELTA_RUN, help="the run_context_worst_delta folder")
    args = ap.parse_args()
    fig, table = args.fig / CURVATURE_DIRS[args.curvature], args.table / CURVATURE_DIRS[args.curvature]
    frames, unpaired, levels = {}, {}, {}
    for spec in args.frame:
        name, folder = spec.split("=", 1)
        frames[name], unpaired[name] = rows_of(Path(folder))
        levels[name] = snap(LEVELS, frame_targets(Path(folder)))
        if args.curvature != "realized":
            frames[name] = use_predicted_curvature(frames[name], Path(folder),
                                                   args.tube_run if args.curvature == "tube" else args.predicted_run)
    for d in (fig, table):
        d.mkdir(parents=True, exist_ok=True)
    if args.figure_frame in frames:
        context_bound.plot(frames[args.figure_frame], unpaired[args.figure_frame], fig, name="context_bound")
        folder = Path(dict(spec.split("=", 1) for spec in args.frame)[args.figure_frame])
        ball = args.ball or next((p for p in (folder / "context_ball" / "ball.npz",      # on these runs' draws
                                              folder / "direction_gap" / "ball.npz") if p.exists()),
                                 folder / "context_ball" / "ball.npz")
        if args.curvature == "tube":     # every curvature estimate the frame has, each in Theorem 1's recursion
            rows = use_estimates(frames[args.figure_frame], folder, ball, args.predicted_run, args.worst_delta_run,
                                 args.tube_run, args.actual_run)
            write_points_table(rows, table)
            targets = frame_targets(folder)
            for lv in snap(FLOW_LEVELS, targets):                              # the per-step figures: top level
                curves = {}
                for r in rows:
                    if abs(np.log(r["dc_fro"] / lv)) < 0.05:
                        curves[r["family"]] = flow_step_curves(folder, r["id"], ball, args.predicted_run,
                                                               args.worst_delta_run, tube_run=args.tube_run,
                                                               actual_run=args.actual_run)
                context_bound.plot_flow_steps(curves, args.fig, f"context_bound_flow_steps_{lv:.0f}")
        if args.curvature == "tube" and ball.exists():   # the comparison of curvature estimates: the tube's folder
            c_path = folder / args.worst_delta_run / "C.npz"
            if c_path.exists():                  # polarization: the ball dominates ||H_zz||_op on the same states
                m_ball, C = np.load(ball)["M_ball"], np.load(c_path)["C"]
                if m_ball.shape == C.shape and np.any(C > m_ball * (1 + 1e-6)):
                    print(f"note: ||H_zz||_op above the ball at {int(np.sum(C > m_ball))} step-draws (the ball's power "
                          "method is under-converged there); the worst-case constant takes the max of the two")
            print("\n".join(write_block_table(rows, table, snap(CHECK_LEVELS, targets))))
            context_bound.plot(rows, unpaired[args.figure_frame], fig, name="context_bound_comparison",
                               worst=True)
    print("\n".join(write_ratio_table(ratio_table(frames, levels), table)))


if __name__ == "__main__":
    main()
