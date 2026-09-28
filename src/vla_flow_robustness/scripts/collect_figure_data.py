"""Full GPU results -> the compact data behind every figure (CPU, about a minute).

    python -m vla_flow_robustness.scripts.collect_figure_data --results results --out data/figures

    perturbation_scale.json            per condition: level, ||Delta o|| (absolute, relative to ||o||), ||Delta c|| (Frobenius,
                         relative Frobenius, largest per-layer spectral norm), paired RMS, W2, the patch of a
                         patch direction; the unpaired floor
    perturbation_scale_clouds.npz      final executed chunks (S z_N) of the clean cloud and every perturbation_scale condition
    camera_inputs/       the clean and perturbed camera images shown in the camera_inputs figures
    flow_fields.npz      plane basis, velocity grids and clouds (executed coordinates only)
    flow_steps.json      the clean-vs-clean floor at this draw count, and per condition: ||Delta o||, ||Delta c||,
                         W2 and, per first-order row 1-3, per flow step k the rms of S delta_k, S delta_hat_k, the
                         accumulated residual, S phi_k; B and rho, and beside B the direction-keeping
                         B_propagated (T2 and the envelope from run_propagated_curvature)
    probability_mass.json  per clean coverage (0.7, 0.8, 0.95): the sublevel set A_τ of -log p for the Gaussian
                         density of the leading REGION_PCS principal components of the clean chunk, fitted to
                         results/calibration (its level c, P-hat(A_τ)), and per condition Q(A_τ), its
                         Clopper-Pearson lower bound and Theorem 2 at B (eq. 53, sample form eq. 60)
    region_overlap_<q>.npz  per coverage in REGION_OVERLAP_COVERAGES: the clean region A_τ on the leading PC
                         plane, the clean executed chunks, and the perturbed cloud Q at REGION_OVERLAP_IDS with
                         its membership (the region_overlap figures)
    flow_residuals.json  per condition, per flow step: the rms and n_eff of the local residuals e^zz, e^cc, e^zc of
                         eqs. 67-69 and of the e_k they sum to, with the identity's numerical gap
    patch_heatmaps.npz   patch scores s(R) [cameras, 16, 16], the clean camera inputs, the worst and random directions
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from ..frame_analysis.conditions import CAMERA_INPUT_IDS, EXTRA_SET, FIELD_ROWS, FLOW_STEPS
from ..robustness_bound.flow_deviation import (
    bound,
    context_slack,
    flow_slack,
    forcing,
    n_eff,
    prediction_error,
    rms,
    rms_interval,
    step_statistics,
)
from ..robustness_bound.region import cp_lower, fit_density, fit_kde, fit_kde_nd, level, margin, mass_bound, nll
from ..robustness_bound.transport import ACTION_DIM, N_EXEC, executed, paired_rms, w2

FAMILIES = {"aug_brightness_both": "brightness", "aug_noise_both": "noise", "cam_wrist_yaw": "wrist_yaw",
            "patch_worst": "patch_worst", "patch_random": "patch_random"}
MEASURED = ("du_norm", "du_rel", "dc_fro", "dc_fro_rel", "dc_op", "patch")      # "patch": patch directions only
N_PLANE = N_EXEC * ACTION_DIM
ROWS = ("1", "2", "3")                          # first-order rows of frame_analysis/flow_steps
REGION_COVERAGES = (0.7, 0.8, 0.95)           # clean coverage of the sublevel sets A_τ compared (Section 4.3)
REGION_PCS = 3            # the density behind A_τ is that of the leading principal components of the clean chunk
REGION_DENSITY = "kde"    # "kde" (two or three components: the data's own level sets) or "gaussian" (ellipsoids)
MASS_ALPHA = 0.05


def final_executed(run, name):
    return executed(np.load(run / "clouds" / f"{name}.npz")["z"])


def collect_perturbation_scale(run, out):
    clean = final_executed(run, "clean_s0")
    clouds, rows = {"clean": clean}, []
    for line in (run / "conditions.jsonl").read_text().splitlines():
        c = json.loads(line)
        family = FAMILIES.get(c["id"].rsplit("_", 1)[0])
        if family is None:
            continue
        a_prime = clouds[c["id"]] = final_executed(run, c["id"])
        rows.append({"id": c["id"], "family": family, "level": c["level"], **{k: c[k] for k in MEASURED if k in c},
                     "paired_rms": paired_rms(clean, a_prime), "w2": w2(clean, a_prime)})
    rows.sort(key=lambda r: (r["family"], r["level"]))
    floor = w2(clean, final_executed(run, "clean_s1"))
    (out / "perturbation_scale.json").write_text(json.dumps({"floor": floor, "rows": rows}, indent=1))
    np.savez_compressed(out / "perturbation_scale_clouds.npz", **clouds)
    (out / "camera_inputs").mkdir(exist_ok=True)
    done = {r["id"] for r in rows}
    for stem in ["clean", *(i for i in CAMERA_INPUT_IDS if i in done)]:
        for cam in ("agentview", "wrist"):
            shutil.copy(run / "inputs" / f"{stem}_{cam}.png", out / "camera_inputs" / f"{stem}_{cam}.png")


def collect_fields(run, out):
    basis = np.load(run / "fields" / "plane_basis.npz")
    arrays = {k: basis[k] for k in ("a", "b", "na", "nb", "lo", "hi")}
    arrays.update(u1=basis["u1"][:N_PLANE], u2=basis["u2"][:N_PLANE], mu=basis["mu"][:N_PLANE])
    for ctx in ["clean", *FIELD_ROWS]:
        arrays[f"v/{ctx}"] = np.load(run / "fields" / f"{ctx}.npz")["v"][..., :N_PLANE]
        arrays[f"cloud/{ctx}"] = final_executed(run, "clean_s0" if ctx == "clean" else ctx)
    np.savez_compressed(out / "flow_fields.npz", **arrays)


def clean_floor(scale_run, n):
    """Unpaired clean-vs-clean W2 on `n` draws: what two independent clean samples of this size differ by.

    Sliced to the draw count of the run it is drawn under, so a panel never mixes sample sizes."""
    a = final_executed(scale_run, "clean_s0")[:n]
    b = final_executed(scale_run, "clean_s1")[:n]
    return w2(a, b) if min(len(a), len(b)) == n else float("nan")


RAY_OF = {"brightness": "ray_brightness", "noise": "ray_noise", "wrist_yaw": "ray_wrist_yaw"}
PAIRED = ("n", "checkpoint", "frame")             # run.json fields an a-priori run must share with its flow_steps run


def prior_rows(apriori, run):
    """The conditions of a run_apriori folder, after checking that it belongs to this flow_steps run: same frame,
    checkpoint and draw count, and its clean trajectory is this run's. {} if there is no such folder."""
    if apriori is None or not (apriori / "conditions.json").exists():
        return {}
    mine, theirs = (json.loads((d / "run.json").read_text()) for d in (run, apriori))
    clash = [k for k in PAIRED if mine.get(k) != theirs.get(k)]
    if clash or Path(theirs["clean"]).resolve() != (run / "clean.npz").resolve():
        raise SystemExit(f"{apriori} was not run on {run}: {clash or 'another clean.npz'}")
    return json.loads((apriori / "conditions.json").read_text())


def prior_row(apriori, prior, m, cid, n):
    """Row 0 of one condition, its ||J_VLM Delta o|| and the per-step forcing norms ||J^c_k J_VLM Delta o|| of
    eq. 46 (None in a run from before them), or (None, None, None) if the a-priori run does not hold the condition.
    The two runs must have perturbed the same image: the same ||Delta o|| and, for a patch direction, the same
    directions file."""
    entry = prior.get(cid)
    if entry is None or not (apriori / f"{cid}.npz").exists():
        return None, None, None
    if not np.isclose(entry["du_norm"], m["du_norm"], rtol=1e-6) or \
            entry.get("directions_sha1") != m.get("directions_sha1"):
        raise SystemExit(f"{cid}: {apriori} perturbed another image than the flow_steps run")
    stored = np.load(apriori / f"{cid}.npz")
    forcing = stored["forcing_norm"] if "forcing_norm" in stored.files else None
    return executed(stored["delta_hat_prior"])[:, :n], entry["dc_hat_fro"], forcing


FRAMES = Path(__file__).resolve().parents[1] / "frame_analysis" / "frames"


def regions_from(calib, clean, k=REGION_PCS, density=REGION_DENSITY, coverages=REGION_COVERAGES):
    """The clean action regions of Section 3.4, A_τ = {a : f(a) <= c} with f = -log p of a density of the leading k
    principal components of the clean executed chunk -- a kernel density estimate (the data's own level sets; two
    or three components) or a Gaussian: the components and the density come from the first half of the calibration draws,
    the level c of each coverage from the second half, and on the clean flow-steps draws `clean` (independent of
    both) the membership, P-hat(A_τ) and the margins d_i that Theorem 2 needs.

    In the executed chunk's 70 dimensions the Gaussian's smallest eigenvalue is ~1e-5 (near-deterministic action
    coordinates), so the Euclidean margin to the full ellipsoid is set by that direction (~0.01 action units) and
    Theorem 2 is empty at every measured W2, while Q(A_τ) barely moves: the perturbations do not act along those
    coordinates. On the leading components the region is a cylinder over a k-dimensional ellipsoid; its margin is the
    distance to the set inside the component subspace (an orthogonal projection never shortens a displacement, and
    the nearest exit lies in the subspace), and for k = 2 the region is the set the region_overlap figure draws.
    {"density", "mu", "components" [k, 70], "n_fit", "n_level", q: {"c", "P_A", "inside", "d"}}."""
    calib = np.asarray(calib, dtype=np.float64)
    half = len(calib) // 2
    mu = calib[:half].mean(0)
    components = np.linalg.svd(calib[:half] - mu, full_matrices=False)[2][:k]
    project = lambda a: (np.asarray(a, dtype=np.float64) - mu) @ components.T          # noqa: E731
    fit = fit_kde_nd if density == "kde_nd" else fit_kde if density == "kde" and k in (2, 3) else fit_density
    dens = fit(project(calib[:half]))
    out = {"density": dens, "mu": mu, "components": components, "n_fit": half, "n_level": len(calib) - half}
    f = nll(dens, project(clean))
    for q in coverages:
        c = level(dens, project(calib[half:]), q)
        inside = f <= c
        out[q] = {"c": c, "P_A": float(inside.mean()), "inside": inside, "d": margin(dens, c, project(clean))}
    return out


def region_nll(reg, a):
    """f(a) of the region's density, for chunks a in the executed coordinates."""
    return nll(reg["density"], (np.asarray(a, dtype=np.float64) - reg["mu"]) @ reg["components"].T)


# Every size either figure draws. The two pick different subsets: the `_true` figure wants sizes where Theorem 2
# at the measured W2 still returns something (it is vacuous by 100), the plain one wants sizes where the shift is
# visible (it is under a fifth of a clean standard deviation below 50).
REGION_OVERLAP_IDS = ("ray_brightness_5", "ray_brightness_20", "ray_brightness_50",
                      "ray_brightness_100", "ray_brightness_200")
REGION_OVERLAP_COVERAGE = 0.95
REGION_OVERLAP_COVERAGES = (0.95, 0.8)      # the sets nest, so a lower coverage is a smaller, tighter region


def region_overlap(reg, clean, run, ids=REGION_OVERLAP_IDS, coverage=REGION_OVERLAP_COVERAGE, pair=(0, 1)):
    """The region_overlap figure's data: the clean region A_τ against the perturbed cloud Q at a few sizes.

    One plane (the leading two components by default, which is where the brightness shift lives), the clean
    executed chunks that P-hat(A_τ) and the margins are measured on, and each perturbed cloud in the same
    coordinates, with the membership f(a) <= c that each Q(A_τ) counts.

    `outline` is f minimized over the components not drawn, whose sublevel set at the same c is exactly the SHADOW
    of A_τ on the plane: every point of A_τ lies inside that curve, but membership is decided in all REGION_PCS
    components, so a point inside the curve can be outside the set -- by 2.3 points of the cloud at the smallest
    size drawn here and 8.8 at the largest, always in the figure's favour, which is why the figure names it a
    shadow. The curve is the aid; the Q in the panel title is the measurement. Minimizing f rather than projecting
    the rasterized set gives the same boundary as a smooth field, which the 128-cell grid of the three-dimensional
    estimate would otherwise render as a staircase.

    {"pair", "coverage", "c", "P_A", "axis_0", "axis_1", "outline", "clean", "clean_inside", "ids",
     "pts_<id>", "in_<id>"}.
    """
    dens, g = reg["density"], reg[coverage]
    if dens["kind"] != "kde":
        raise ValueError("the overlap figure draws the kernel density's own level set; set REGION_DENSITY = 'kde'")
    a, b = pair
    other = tuple(i for i in range(dens["grid_f"].ndim) if i not in pair)

    def project(x):
        return (np.asarray(x, dtype=np.float64) - reg["mu"]) @ reg["components"].T

    out = {"pair": np.array(pair), "coverage": float(coverage), "c": float(g["c"]), "P_A": float(g["P_A"]),
           "axis_0": dens["axes"][a], "axis_1": dens["axes"][b],
           "outline": dens["grid_f"].min(axis=other) if other else dens["grid_f"],
           "clean": project(clean)[:, :3], "clean_inside": np.asarray(g["inside"], dtype=bool),
           "ids": np.array(list(ids))}
    for cid in ids:
        path = run / f"{cid}.npz"
        if not path.exists():
            continue
        a_prime = executed(np.load(path)["z_prime"])[-1]
        out[f"pts_{cid}"] = project(a_prime)[:, :3]
        out[f"in_{cid}"] = region_nll(reg, a_prime) <= g["c"]
    return out


def context_direction_rows(path):
    """run_context_direction's per-family propagated remainder: {family: [N+1, draws] at the UNIT direction}.

    The chain is linear and a ray's or a patch direction's image direction is fixed, so the term at size theta is
    theta^2 / 2 times this. Keys are matched to conditions.family: the run stores bare names for the rays
    ("brightness" -> the "ray_brightness" family) and already-qualified names for the patch directions
    ("patch_worst"). The 8-bit operator families (conditions.FLOW_STEP_LEVELS: brightness, noise, wrist_yaw as
    image operators) can NEVER appear here -- their direction turns with the level, so there is no one unit
    direction to propagate; a directional T2 for them has to be computed per condition.

    {} when the run is absent, and then only eq. 41's operator-norm T2 is reported.
    """
    if path is None or not (path / "families.npz").exists():
        return {}
    return {k if k.startswith(("ray_", "patch_")) else f"ray_{k}": v
            for k, v in np.load(path / "families.npz").items()}


def propagated_rows(path, run, gap):
    """run_propagated_curvature's per-condition arrays, {id: (its conditions.json entry, {"s", "M_VLM", "M_VLM_max"
    [S], "full", "executed" [S, N+1, draws], ...})}, at the unit direction, after checking that the run belongs to
    this flow_steps run (frame, checkpoint) and was drawn on the same full-state clean draws as the gap run, whose
    M_dir it is paired with draw by draw. {} when the run is absent: then no condition carries a B_propagated."""
    if path is None or not (path / "conditions.json").exists():
        return {}
    mine, theirs = (json.loads((d / "run.json").read_text()) for d in (run, path))
    clash = [k for k in ("checkpoint", "frame") if mine.get(k) != theirs.get(k)]
    if gap is not None and (gap / "run.json").exists() and \
            json.loads((gap / "run.json").read_text()).get("full") != theirs.get("full"):
        clash.append("full (the clean draws of the gap run)")
    if clash:
        raise SystemExit(f"{path} was not run with {run} and {gap}: {clash}")
    return {cid: (entry, dict(np.load(path / f"{cid}.npz")))
            for cid, entry in json.loads((path / "conditions.json").read_text()).items()
            if (path / f"{cid}.npz").exists()}


def segment_record(record, prop, du_norm, clean_point=False):
    """The record of B_propagated: T2 and the envelope's backbone drive from the propagated remainder of
    run_propagated_curvature, (1/2) ||Delta o||^2 times its max over the segment grid per step and draw, and
    M_VLM in rho_c raised (never lowered) to the largest ladder value seen on the segment.

    With `clean_point` only s = 0 is used, which needs the clean o alone: that is a leading-order a priori
    prediction, like B_directional, NOT a bound, because the clean-point Hessian does not bound the segment
    integral of eq. 42. The arrays are cut to the draws of record["norms"], the set T3 is averaged over."""
    if prop["s"][0] != 0:
        raise ValueError("run_propagated_curvature's grid must start at s = 0")
    draws = record["norms"]["a"].shape[1]
    if prop["executed"].shape[-1] < draws:
        raise ValueError(f"{prop['executed'].shape[-1]} draws of the propagated remainder for {draws} of the bound")
    sl = slice(0, 1) if clean_point else slice(None)
    scale = 0.5 * du_norm**2
    m_vlm = float(np.max(np.maximum(prop["M_VLM"], prop["M_VLM_max"])[sl]))
    return {**record,
            "ec_segment": scale * prop["executed"][sl].max(0)[:, :draws],
            "ec_segment_full": scale * prop["full"][sl].max(0)[:, :draws],
            "constants": {**record["constants"], "M_VLM": max(float(record["constants"]["M_VLM"]), m_vlm)}}


def curvature_rows(curvature, run):
    """The (D) constants of run_curvature, after checking the run belongs to this flow_steps run: {} without it."""
    if curvature is None or not (curvature / "conditions.json").exists():
        return {}
    mine, theirs = (json.loads((d / "run.json").read_text()) for d in (run, curvature))
    clash = [k for k in ("checkpoint", "frame") if mine.get(k) != theirs.get(k)]
    if clash or Path(theirs["clean"]).resolve() != (run / "clean.npz").resolve():
        raise SystemExit(f"{curvature} was not run on {run}: {clash or 'another clean.npz'}")
    return json.loads((curvature / "conditions.json").read_text())


def curvature_row(curvature, rows, m, cid, gap=None):
    """The constants and the full-state ||delta_hat_k|| of one condition, or None if the run does not hold it."""
    entry = rows.get(cid)
    if entry is None or not (curvature / f"{cid}.npz").exists():
        return None
    if not np.isclose(entry["du_norm"], m["du_norm"], rtol=1e-6) or \
            entry.get("directions_sha1") != m.get("directions_sha1"):
        raise SystemExit(f"{cid}: {curvature} perturbed another image than the flow_steps run")
    stored = np.load(curvature / f"{cid}.npz")
    # M_VLM: the largest value on the eps ladder. Where the ladder has a plateau it is that value; where the backbone's
    # directional curvature keeps growing toward the clean point (the patch and wrist-yaw directions) it is the finest
    # scale resolved, the conservative choice, and the a posteriori check says whether it held
    # The joint directional constant of eq. 38 comes from run_direction_gap; run_curvature supplies M_VLM and the
    # full-state row-0 norm. Without a gap run there is no flow curvature to use, so the condition carries no bound.
    gap_path = None if gap is None else gap / f"{cid}.npz"
    if gap_path is None or not gap_path.exists():
        return None
    return {"constants": {"M_flow": np.load(gap_path)["M_dir"],
                          "M_VLM": max(entry["M_VLM"], entry["M_VLM_max"])},
            "first_order_norm": stored["first_order_norm"], "dc_hat_norm": entry["dc_hat_norm"],
            "vlm": {k: entry[k] for k in ("M_VLM", "M_VLM_max", "vlm_eps", "vlm_gap", "vlm_ladder")}}


def constants_summary(M):
    """The joint curvature constant of a condition as JSON: per flow step, the median and the largest over draws."""
    out = {"M_VLM": float(M["M_VLM"])}
    x = np.asarray(M["M_flow"], dtype=np.float64)
    if x.ndim == 2:
        out["M_flow"] = {"median": [float(v) for v in np.median(x, axis=1)],
                         "max": [float(v) for v in x.max(axis=1)]}
    else:
        out["M_flow"] = {"value": [float(v) for v in np.atleast_1d(x)]}
    return out


def finite(v):
    """inf (a diverged envelope) as None, which JSON can carry, in a number or a list of them."""
    if isinstance(v, list):
        return [finite(x) for x in v]
    return None if isinstance(v, float) and not np.isfinite(v) else v


def collect_flow_steps(run, calibration, directions, out, gap=None, ec_dir=None, scale_run=None, apriori=None, context_error=None,
                       residuals=None, operator_norms=None, curvature=None, propagated=None):
    """flow_steps.json: per condition and first-order row, the per-step statistics (with W2(P_k, Q_k) on row 1) and
    the record of the a priori bound B = first-order term + context slack + flow slack, per flow step and at the
    endpoint with its bootstrap interval, the n_eff of the first-order term, the paired RMS and whether B dominates
    it. The first-order term is row 0 of run_apriori (Delta c-hat = J_VLM Delta o) where that run holds the condition
    and row 1 (the exact Delta c) otherwise, recorded as bound.context; the slacks need run_operator_norms and the
    (D) constants of run_curvature, and are 0 without them (then B is the first-order prediction, which the figures
    say). Beside B, bound.B_propagated keeps the backbone remainder's direction in T2 and in the envelope
    (run_propagated_curvature via `propagated`; flow_deviation form="segment", segment=True). Control conditions
    go to "floors", not to the curves.
    probability_mass.json: for each clean coverage of REGION_COVERAGES the sublevel set A_τ and per condition Q(A_τ),
    its Clopper-Pearson bound and Theorem 2 at B, at the ends of its interval, at the paired RMS and at the bound
    with the true Delta c."""
    meta = json.loads((run / "conditions.json").read_text())
    sha1 = hashlib.sha1(directions.read_bytes()).hexdigest() if directions.exists() else None
    stale = [cid for cid, m in meta.items() if m["op"] == "direction" and m.get("directions_sha1") != sha1]
    if stale:
        raise SystemExit(f"{', '.join(stale)} used another {directions}; delete them from {run} and rerun")
    clean = np.load(run / "clean.npz")
    z, v = executed(clean["z"]), executed(clean["v"])
    dt = -1.0 / len(v)                                                  # psi_k(z) = z - v / N
    h = 1.0 / len(v)
    calib = executed(np.load(calibration / "clean.npz")["z"])
    a = z[-1]
    reg = regions_from(calib, a)
    prior = prior_rows(apriori, run)
    curv = curvature_rows(curvature, run)
    ec_rows = context_direction_rows(ec_dir)
    prop_rows = propagated_rows(propagated, run, gap)
    gap_direction = (json.loads((gap / "run.json").read_text()).get("direction")
                     if gap is not None and (gap / "run.json").exists() else None)
    if residuals is not None and (residuals / "run.json").exists():      # its draws must be this run's
        mine, theirs = (json.loads((d / "run.json").read_text()) for d in (run, residuals))
        if any(mine[k] != theirs.get(k) for k in ("frame", "checkpoint")):
            raise SystemExit(f"{residuals} is of another frame or checkpoint than {run}")
        if theirs.get("clean") and Path(theirs["clean"]).resolve() != (run / "clean.npz").resolve():
            raise SystemExit(f"{residuals} was not run on {run / 'clean.npz'}")
    errors = json.loads(context_error.read_text()) if context_error is not None and context_error.exists() else {}
    if errors:                                  # the context errors and exact forcings must be of this frame and model
        mine, theirs = (json.loads((d / "run.json").read_text()) for d in (run, context_error.parent))
        if any(mine[k] != theirs.get(k) for k in ("frame", "checkpoint")):
            raise SystemExit(f"{context_error.parent} is of another frame or checkpoint than {run}")
    e_c_floor = max((r["e_c_fro"] for r in errors.values() if r.get("control")), default=0.0)
    norms = dict(np.load(operator_norms)) if operator_norms is not None and operator_norms.exists() else None
    per_step = operator_norms.with_name("step_norms.npz") if norms is not None else None
    step_ops = dict(np.load(per_step)) if per_step is not None and per_step.exists() else None
    exact = operator_norms.with_name("exact_norms.npz") if norms is not None else None
    if exact is not None and exact.exists():    # the SVD of the 70-row maps, over power iteration (a lower bound)
        e = dict(np.load(exact))
        norms = {**norms, "tau": e["tau"], "sigma": e["sigma"]}
        step_ops = {"tau": e["tau_steps"], "sigma": e["sigma_steps"]}
    summary, floors, mass = {}, {}, {q: [] for q in REGION_COVERAGES}
    for cond in FLOW_STEPS + EXTRA_SET:
        path = run / f"{cond['id']}.npz"
        if cond["id"] not in meta or not path.exists():
            if cond["id"] in meta:              # recorded, then removed: report it rather than dying on the load
                print(f"{cond['id']}: no {path.name}, skipped", flush=True)
            continue
        m, pert = meta[cond["id"]], np.load(path)
        z_prime = executed(pert["z_prime"])
        a_prime, delta = z_prime[-1], z_prime - z
        delta_hat = {r: executed(pert[f"delta_hat_{r}"]) for r in ROWS}
        row_0, dc_hat_fro, g = prior_row(apriori, prior, m, cond["id"], len(a))
        if row_0 is not None:                                       # row 0: Delta c-hat = J_VLM Delta o, a priori
            delta_hat = {"0": row_0, **delta_hat}
        driver = "0" if "0" in delta_hat else "1"
        if cond.get("control"):                 # the float32 floor of the run along this direction, per row; the
            floors[cond["family"]] = {r: rms(delta[-1] - delta_hat[r][-1]) for r in ("0", "1") if r in delta_hat}
                                                # control is also the family's 1e-4 point, drawn hollow
        phi = forcing(v, executed(pert["v_prime"]), dt)
        W2 = w2(a, a_prime)
        rows = {r: {"steps": step_statistics(delta, d, phi),
                    "endpoint": {**bound(d[-1], delta[-1], W2), **prediction_error(d[-1], delta[-1])}}
                for r, d in delta_hat.items()}
        for k, s in enumerate(rows["1"]["steps"]):                  # W2(P_k, Q_k) of the executed coordinates
            s["w2"] = w2(z[k], z_prime[k]) if k else 0.0
        first = np.array([s["first_order"] for s in rows[driver]["steps"]])
        curve = curvature_row(curvature, curv, m, cond["id"], gap) if driver == "0" else None
        if curve is not None and not np.isclose(curve["dc_hat_norm"], dc_hat_fro, rtol=1e-3):
            raise SystemExit(f"{cond['id']}: run_curvature and run_apriori disagree on ||Delta c-hat||")
        record = {"du_norm": m["du_norm"], "h": h, "norms": norms, "step_norms": step_ops, "forcing_norm": g,
                  **({} if curve is None else curve)}
        if (ec := ec_rows.get(cond["family"])) is not None:   # T2 directional: scale the unit-direction chain
            record["ec_propagated"] = 0.5 * m["du_norm"] ** 2 * np.asarray(ec, dtype=np.float64)
        if curve is not None and norms is not None:     # the constants set the draw count; cut the norms to it
            nd = np.asarray(curve["constants"]["M_flow"]).shape[-1]
            if nd < norms["a"].shape[1]:
                record["norms"] = {k: v[..., :nd] for k, v in norms.items()}
                record["step_norms"] = None if step_ops is None else {k: v[..., :nd] for k, v in step_ops.items()}
                record["forcing_norm"] = None if g is None else g[..., :nd]
                record["first_order_norm"] = curve["first_order_norm"][..., :nd]
        usable = norms is not None and curve is not None
        slack_c, slack_f = context_slack(record), flow_slack(record)
        slack = slack_c + slack_f
        # T2 in its DIRECTIONAL form, reported beside eq. 41's operator norm rather than instead of it: B stays
        # eq. 41 as printed, and B_directional (s = 0 only, leading order in ||Delta o||, see
        # flow_deviation.context_slack) carries the tight prediction. None when
        # run_context_direction does not cover this family.
        slack_c_dir = context_slack(record, form="directional")
        B_directional = B_directional_steps = None
        B_steps = exact_B = exact_steps = B_refined = None
        B_prop = B_prop_steps = B_prop_clean = slack_c_prop = slack_f_prop = slack_c_clean = slack_f_clean = None
        constants = None
        if usable:
            constants = constants_summary(record["constants"])
            if g is not None:                   # the form of draft 14's eq. 46, for reference
                B_refined = float(first[-1]) + context_slack(record, refined=True) \
                    + flow_slack(record, refined=True)
            if step_ops is not None:            # the same theorem at every flow step k, S on the executed z_k
                B_steps = [float(first[k]) + context_slack(record, k) + flow_slack(record, k) for k in range(len(first))]
            if slack_c_dir is not None:         # the same B with T2 directional; T1 and T3 are untouched
                B_directional = float(first[-1]) + slack_c_dir + slack_f
                if step_ops is not None:
                    B_directional_steps = [float(first[k]) + context_slack(record, k, form="directional")
                                           + flow_slack(record, k) for k in range(len(first))]
            # T2 and the envelope with the backbone remainder carried WITH its direction (run_propagated_curvature):
            # no sigma, no ||J^c_k|| drive. T1 is untouched; T3 keeps its state-space operator norms
            if (found := prop_rows.get(cond["id"])) is not None:
                entry, prop = found
                if not np.isclose(entry["du_norm"], m["du_norm"], rtol=1e-6):
                    raise SystemExit(f"{cond['id']}: {propagated} perturbed another image than the flow_steps run")
                seg = segment_record(record, prop, m["du_norm"])
                slack_c_prop, slack_f_prop = context_slack(seg, form="segment"), flow_slack(seg, segment=True)
                B_prop = float(first[-1]) + slack_c_prop + slack_f_prop
                if step_ops is not None:
                    B_prop_steps = [float(first[k]) + context_slack(seg, k, form="segment")
                                    + flow_slack(seg, k, segment=True) for k in range(len(first))]
                clean_pt = segment_record(record, prop, m["du_norm"], clean_point=True)
                slack_c_clean, slack_f_clean = context_slack(clean_pt, form="segment"), flow_slack(clean_pt, segment=True)
                B_prop_clean = float(first[-1]) + slack_c_clean + slack_f_clean
            # the same bound if the context displacement were known exactly: row 1 drives it, the backbone's term is
            # gone (M_VLM = 0), rho_c is the measured ||Delta c|| and the envelope carries row 1's full-state norm
            # (run_context_error --clean; none without it)
            exact_forcing = None if context_error is None else context_error.parent / "forcing" / f"{cond['id']}.npz"
            stored = dict(np.load(exact_forcing)) if exact_forcing is not None and exact_forcing.exists() else {}
            if "first_order_norm" in stored:
                known = {**record, "constants": {**record["constants"], "M_VLM": 0.0}, "dc_hat_norm": m["dc_fro"],
                         "forcing_norm": stored["forcing_norm"], "first_order_norm": stored["first_order_norm"]}
                exact_B = rows["1"]["endpoint"]["first_order"] + flow_slack(known)
                if step_ops is not None:
                    exact_steps = [s["first_order"] + flow_slack(known, k) for k, s in enumerate(rows["1"]["steps"])]
        lo, hi = rms_interval(delta_hat[driver][-1])
        paired = rms(delta[-1])
        B = float(first[-1]) + slack if usable else None
        summary[cond["id"]] = {
            "family": cond["family"], "theta": cond["theta"], **{key: m[key] for key in MEASURED if key in m},
            "w2": W2, "paired_rms": paired, "coupling_excess": float(np.sqrt(max(paired**2 - W2**2, 0.0))),
            "rows": rows,
            "bound": {"context": "estimated" if driver == "0" else "exact", "row": driver,
                      "first_order": float(first[-1]), "slack_context": slack_c, "slack_flow": slack_f,
                      # eq. 41's T2 is "slack_context"; the directional form of the same term is reported beside
                      # it (run_context_direction), never instead of it. B is eq. 41 as printed and B_directional
                      # is the same sum with T2 directional -- a leading-order prediction, not a bound
                      "slack_context_directional": slack_c_dir,
                      "B_directional": B_directional, "B_directional_steps": B_directional_steps,
                      # the direction-keeping bound: T2 and the envelope's backbone drive propagated as vectors,
                      # sup over the segment grid (B_propagated); at the clean image alone (B_propagated_clean) it
                      # is a leading-order a priori prediction, like B_directional, not a bound
                      "slack_context_propagated": slack_c_prop, "slack_flow_propagated": slack_f_prop,
                      "B_propagated": B_prop, "B_propagated_steps": B_prop_steps,
                      "slack_context_propagated_clean": slack_c_clean, "slack_flow_propagated_clean": slack_f_clean,
                      "B_propagated_clean": B_prop_clean,
                      "constants": constants, "vlm": None if curve is None else curve["vlm"],
                      "B_exact_context": exact_B,
                      # the measured Delta c = VLM(o') - VLM(o) is the difference of two contexts of norm ~6e3, whose
                      # float32 forward passes differ by ~0.009 whatever the input change (the controls' e_c): the
                      # bound driven by it inherits that relative noise, so it is read only where Delta c clears the
                      # noise twenty times (5% noise)
                      "exact_context_resolved": bool(m.get("dc_fro", 0.0) >= 20 * e_c_floor) if e_c_floor else None,
                      "B": B, "B_refined": B_refined,
                      # gated with B: without a curvature constant these are the bare first-order bootstrap, and
                      # a band drawn from them is a confidence interval for a bound that was never reported
                      "B_lo": lo + slack if usable else None, "B_hi": hi + slack if usable else None,
                      "steps": list(first), "B_steps": B_steps, "B_exact_context_steps": exact_steps,
                      "n_eff": n_eff(delta_hat[driver][-1]),
                      "dominates_paired_rms": None if B is None else bool(B >= paired)}}
        if cond["id"] in errors:                                    # eqs. 62-63, a posteriori
            summary[cond["id"]]["context_error"] = {k: errors[cond["id"]][k]
                                                    for k in ("dc_fro", "dc_hat_fro", "e_c_fro", "cos")}
        bd = summary[cond["id"]]["bound"]
        f_prime = region_nll(reg, a_prime)
        for q in REGION_COVERAGES:
            g = reg[q]
            inside = int(np.sum(f_prime <= g["c"]))
            at = {name: mass_bound(g["d"], x)
                  for name, x in (("bound", B), ("bound_lo", bd["B_hi"]), ("bound_hi", bd["B_lo"]),
                                  ("bound_at_paired_rms", paired), ("bound_at_w2", W2))}
            at["bound_exact_context"] = None if exact_B is None else mass_bound(g["d"], exact_B)
            mass[q].append({"id": cond["id"], "family": cond["family"], "theta": cond["theta"],
                            "du_norm": m["du_norm"], "B": B, "w2": W2, "n_eff": bd["n_eff"],
                            "Q": inside / len(a), "Q_cp": cp_lower(inside, len(a), MASS_ALPHA), **at})
    for c in summary.values():                  # a shift within ten floors of its direction is not resolved
        floor = floors.get(RAY_OF.get(c["family"], c["family"]), {}).get(c["bound"]["row"])
        c["resolved"] = None if floor is None else bool(c["paired_rms"] >= 10 * floor)
    floor = clean_floor(scale_run, len(a)) if scale_run is not None and scale_run.exists() else float("nan")
    for c in summary.values():                  # a diverged envelope gives B = inf, which JSON cannot carry
        c["bound"] = {k: finite(v) for k, v in c["bound"].items()}
    for q_rows in mass.values():
        for r in q_rows:                        # a condition with no usable B carries B = NaN, and Theorem 2 at it
            for k in ("B", "bound", "bound_lo", "bound_hi",      # is NaN too: JSON cannot carry either, and the
                      "bound_at_paired_rms", "bound_at_w2",      # figures already read None and NaN alike
                      "bound_exact_context"):
                r[k] = finite(r[k])
    (out / "flow_steps.json").write_text(json.dumps(
        {"floor": floor, "n": len(a), "floors": floors,
         "constants": {"source": "run_direction_gap: the joint directional curvature M_dir of eq. 38, maxed over "
                                 "the interpolation grid; an estimate of the local curvature envelope, never a "
                                 "certified supremum. Its direction is `direction`: 'apriori' builds v_k from "
                                 "[delta_hat_k; Delta c-hat] (row 0, no perturbed model evaluation), 'realized' "
                                 "from [delta_k; Delta c]. A condition with no M_dir carries no bound (B is null), "
                                 "rather than the bare first-order term.",
                       "direction": gap_direction},
         "conditions": summary}, indent=1))
    dens = reg["density"]
    (out / "probability_mass.json").write_text(json.dumps(
        {"n": len(a), "n_fit": reg["n_fit"], "n_level": reg["n_level"], "alpha": MASS_ALPHA,
         "coverages": list(REGION_COVERAGES),
         "density": {"kind": dens["kind"], "components": REGION_PCS,
                     **({"bandwidth": dens["bandwidth"]} if dens["kind"] == "kde"
                        else {"shrinkage": dens["shrinkage"], "sd": [float(np.sqrt(x)) for x in dens["evals"][::-1]]})},
         "regions": {f"{q:g}": {"coverage": q, "c": reg[q]["c"], "P_A": reg[q]["P_A"],
                                "margin_median": (float(np.median(reg[q]["d"][reg[q]["inside"]]))
                                                  if reg[q]["inside"].any() else 0.0),
                                "rows": mass[q]} for q in REGION_COVERAGES}}, indent=1))
    for q in REGION_OVERLAP_COVERAGES:
        np.savez_compressed(out / f"region_overlap_{q:g}.npz", **region_overlap(reg, a, run, coverage=q))
    return reg


def collect_patch_heatmaps(run, out):
    patches, directions = np.load(run / "patches.npz"), np.load(run / "directions.npz")
    np.savez_compressed(out / "patch_heatmaps.npz", score=patches["score"], images=patches["images"],
                        **{k: directions[k] for k in directions.files})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("data/figures"))
    ap.add_argument("--ec-dir", default="context_direction",
                    help="subdirectory of --results holding run_context_direction's propagated VLM remainder. It "
                         "is reported as bound.slack_context_directional / bound.B_directional BESIDE eq. 41's "
                         "operator-norm T2 (bound.slack_context / bound.B), never instead of it; the directional "
                         "one is leading order in ||Delta o||. Pass '' to leave the directional term out entirely.")
    ap.add_argument("--propagated", default="vlm_propagated",
                    help="subdirectory of --results holding run_propagated_curvature's propagated backbone remainder, "
                         "reported as bound.B_propagated beside B. Pass '' to leave it out")
    ap.add_argument("--gap", default="direction_gap_apriori",
                    help="subdirectory of --results holding run_direction_gap's joint constants (M_dir)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for stale in ("calibration.json", "curvature.json", "violations.json",      # of the calibrated-constant era
                  "flow_residuals.json", "state_gain.npz"):                    # of draft 14's a posteriori split
        (args.out / stale).unlink(missing_ok=True)
    collect_perturbation_scale(args.results / "perturbation_scale", args.out)
    collect_fields(args.results / "fields", args.out)
    collect_flow_steps(args.results / "flow_steps", args.results / "calibration",
                       args.results / "patches" / "directions.npz", args.out,
                       args.results / args.gap,
                       args.results / args.ec_dir if args.ec_dir else None,
                       args.results / "perturbation_scale", args.results / "apriori",
                       args.results / "context_error" / "context_error.json", args.results / "flow_residuals",
                       args.results / "operator_norms" / "norms.npz", args.results / "curvature",
                       args.results / args.propagated if args.propagated else None)
    collect_patch_heatmaps(args.results / "patches", args.out)
    for name in ("examples.npz", "examples.json"):              # run_input_examples: the perturbation_examples figure
        if (args.results / "input_examples" / name).exists():
            shutil.copy(args.results / "input_examples" / name, args.out / f"input_{name}")


if __name__ == "__main__":
    main()
