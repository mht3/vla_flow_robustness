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
                         accumulated residual, S phi_k; B and rho
    probability_mass.json  per clean coverage (0.7, 0.8, 0.95): the sublevel set A_c of -log p for the Gaussian
                         density of the leading REGION_PCS principal components of the clean chunk, fitted to
                         results/calibration (its level c, P-hat(A_c)), and per condition Q(A_c), its
                         Clopper-Pearson lower bound and Theorem 2 at B (eq. 53, sample form eq. 60)
    region_plane.npz     the calibration draws on the clean cloud's PC plane, which set each belongs to, and the
                         shadow ellipses of the three sets (the region_pc_plane figure)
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
    CONSTANTS,
    TOLERANCE,
    bound,
    context_slack,
    curvature_ratios,
    flow_slack,
    forcing,
    n_eff,
    prediction_error,
    residual_channels,
    rms,
    rms_interval,
    step_statistics,
    violations,
)
from ..robustness_bound.region import cp_lower, fit_density, fit_kde, level, margin, mass_bound, nll
from ..robustness_bound.transport import ACTION_DIM, N_EXEC, executed, paired_rms, w2

FAMILIES = {"aug_brightness_both": "brightness", "aug_noise_both": "noise", "cam_wrist_yaw": "wrist_yaw",
            "patch_worst": "patch_worst", "patch_random": "patch_random"}
MEASURED = ("du_norm", "du_rel", "dc_fro", "dc_fro_rel", "dc_op", "patch")      # "patch": patch directions only
N_PLANE = N_EXEC * ACTION_DIM
ROWS = ("1", "2", "3")                          # first-order rows of frame_analysis/flow_steps
REGION_COVERAGES = (0.7, 0.8, 0.95)           # clean coverage of the sublevel sets A_c compared (Section 4.3)
REGION_PCS = 3            # the density behind A_c is that of the leading principal components of the clean chunk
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


def regions_from(calib, clean, k=REGION_PCS, density=REGION_DENSITY):
    """The clean action regions of Section 3.4, A_c = {a : f(a) <= c} with f = -log p of a density of the leading k
    principal components of the clean executed chunk -- a kernel density estimate (the data's own level sets; two
    or three components) or a Gaussian: the components and the density come from the first half of the calibration draws,
    the level c of each coverage from the second half, and on the clean flow-steps draws `clean` (independent of
    both) the membership, P-hat(A_c) and the margins d_i that Theorem 2 needs.

    In the executed chunk's 70 dimensions the Gaussian's smallest eigenvalue is ~1e-5 (near-deterministic action
    coordinates), so the Euclidean margin to the full ellipsoid is set by that direction (~0.01 action units) and
    Theorem 2 is empty at every measured W2, while Q(A_c) barely moves: the perturbations do not act along those
    coordinates. On the leading components the region is a cylinder over a k-dimensional ellipsoid; its margin is the
    distance to the set inside the component subspace (an orthogonal projection never shortens a displacement, and
    the nearest exit lies in the subspace), and for k = 2 the region is the set the region_pc_plane figure draws.
    {"density", "mu", "components" [k, 70], "n_fit", "n_level", q: {"c", "P_A", "inside", "d"}}."""
    calib = np.asarray(calib, dtype=np.float64)
    half = len(calib) // 2
    mu = calib[:half].mean(0)
    components = np.linalg.svd(calib[:half] - mu, full_matrices=False)[2][:k]
    project = lambda a: (np.asarray(a, dtype=np.float64) - mu) @ components.T          # noqa: E731
    dens = (fit_kde if density == "kde" and k in (2, 3) else fit_density)(project(calib[:half]))
    out = {"density": dens, "mu": mu, "components": components, "n_fit": half, "n_level": len(calib) - half}
    f = nll(dens, project(clean))
    for q in REGION_COVERAGES:
        c = level(dens, project(calib[half:]), q)
        inside = f <= c
        out[q] = {"c": c, "P_A": float(inside.mean()), "inside": inside, "d": margin(dens, c, project(clean))}
    return out


def region_nll(reg, a):
    """f(a) of the region's density, for chunks a in the executed coordinates."""
    return nll(reg["density"], (np.asarray(a, dtype=np.float64) - reg["mu"]) @ reg["components"].T)


def shadow_ellipse(density, L, offset):
    """The image of the ellipsoid {f <= c} under the affine map y -> L y + offset (L [2, k]): the ellipse
    {p : (p - centre)^T cov2^{-1} (p - centre) <= 2c} with centre = L mu + offset and cov2 = L Sigma L^T. It contains
    the image of every point of the ellipsoid; for k = 2 and an invertible L it is the set itself, for k > 2 a
    sample outside the set can still fall inside the shadow (membership is decided in k dimensions)."""
    return L @ density["mu"] + offset, L @ density["cov"] @ L.T


def region_plane(reg, calib):
    """The region_pc_plane figure's data: every calibration draw in the leading components (action units), the
    smallest coverage whose set holds it (len(REGION_COVERAGES) = none; decided in all the components), the levels c,
    and per pair of components the boundary of each set's projection onto that plane: for the kernel density the
    projection of the rasterised set (a cell of the plane is in it if any cell along the other axis is), for a Gaussian
    the shadow ellipse."""
    y = (np.asarray(calib, dtype=np.float64) - reg["mu"]) @ reg["components"].T
    k = y.shape[1]
    if k < 2:
        raise ValueError("the plane figure needs at least two components")
    dens = reg["density"]
    f = nll(dens, y)
    member = np.full(len(y), len(REGION_COVERAGES))
    for i, q in reversed(list(enumerate(REGION_COVERAGES))):
        member[f <= reg[q]["c"]] = i
    pairs = [(0, 1), (0, 2), (1, 2)] if k >= 3 else [(0, 1)]
    out = {"points": y[:, :3], "member": member, "coverages": np.array(REGION_COVERAGES), "k": k,
           "kind": dens["kind"], "pairs": np.array(pairs), **{f"c_{q:g}": reg[q]["c"] for q in REGION_COVERAGES}}
    for a, b in pairs:
        if dens["kind"] == "kde":
            out[f"axis_{a}"], out[f"axis_{b}"] = dens["axes"][a], dens["axes"][b]
            for q in REGION_COVERAGES:
                inside = dens["grid_f"] <= reg[q]["c"]
                other = tuple(i for i in range(inside.ndim) if i not in (a, b))
                out[f"proj_{a}{b}_{q:g}"] = inside.any(axis=other) if other else inside
        else:
            L = np.zeros((2, k))
            L[0, a], L[1, b] = 1.0, 1.0
            out[f"centre_{a}{b}"], out[f"cov_{a}{b}"] = shadow_ellipse(dens, L, np.zeros(2))
    return out


def curvature_rows(curvature, run):
    """The (D) constants of run_curvature, after checking the run belongs to this flow_steps run: {} without it."""
    if curvature is None or not (curvature / "conditions.json").exists():
        return {}
    mine, theirs = (json.loads((d / "run.json").read_text()) for d in (run, curvature))
    clash = [k for k in ("checkpoint", "frame") if mine.get(k) != theirs.get(k)]
    if clash or Path(theirs["clean"]).resolve() != (run / "clean.npz").resolve():
        raise SystemExit(f"{curvature} was not run on {run}: {clash or 'another clean.npz'}")
    return json.loads((curvature / "conditions.json").read_text())


def curvature_row(curvature, rows, m, cid):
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
    return {"constants": {"M_zz": stored["M_zz"], "M_zc": stored["M_zc"], "M_cc": stored["M_cc"],
                          "M_VLM": max(entry["M_VLM"], entry["M_VLM_max"])},
            "first_order_norm": stored["first_order_norm"], "dc_hat_norm": entry["dc_hat_norm"],
            "vlm": {k: entry[k] for k in ("M_VLM", "M_VLM_max", "vlm_eps", "vlm_gap", "vlm_ladder")}}


def constants_summary(M):
    """The constants of a condition as JSON: per flow step, the median and the largest value over draws."""
    out = {"M_VLM": float(M["M_VLM"]), "flavour": "D"}
    for name in ("M_zz", "M_zc", "M_cc"):
        x = np.asarray(M[name], dtype=np.float64)
        out[name] = {"median": [float(v) for v in np.median(x, axis=1)], "max": [float(v) for v in x.max(axis=1)]}
    return out


def condition_violations(record, m, error, residual_path, z, h):
    """The a posteriori check of the (D) constants on this condition: for M_VLM, the measured 2 ||e_c|| / ||Delta o||^2
    against the constant (where e_c clears ten float floors: `error` carries the floor); for the flow constants, the
    eq. 56 ratios of a residual run against the constant of their flow step and draw, flagged "executed_block_only"
    when the run predates the full-state norms (those ratios are recorded but do not refute). None where unmeasured."""
    out = {name: None for name in CONSTANTS}
    if error is not None and error["e_c_fro"] >= 10 * error["floor"]:
        ratio = 2 * error["e_c_fro"] / m["du_norm"] ** 2
        out["M_VLM"] = {"ratio": ratio, "limit": record["constants"]["M_VLM"],
                        "exceeded": bool(ratio > (1 + TOLERANCE) * record["constants"]["M_VLM"])}
    if residual_path is not None and residual_path.exists():
        e = np.load(residual_path)
        draws = record["constants"]["M_zz"].shape[1]
        if "norm_delta" in e.files:                 # the norms over the full state, as the theorem is stated
            ratios = ratios_from_norms(e, draws, m["dc_fro"], h)
            partial = False
        else:                                       # an older run: the 50 x 7 action block only, whose smaller
            delta = (np.load(residual_path.parents[1] / "flow_steps" / f"{m['id']}.npz")["z_prime"] - z)[:, :draws]
            ratios = curvature_ratios(e["e_zz"][:, :draws], e["e_cc"][:, :draws], e["e_zc"][:, :draws], delta,
                                      m["dc_fro"], h)               # ||delta_k|| biases the ratios upward
            partial = True
        out.update({k: {**v, "executed_block_only": partial} for k, v in violations(ratios, record["constants"]).items()})
    return out


def ratios_from_norms(e, draws, dc_norm, h, floor=1e-5):
    """The eq. 56 ratios from the stored full-state norms of a residual run (flow_deviation.curvature_ratios on norms)."""
    d = e["norm_delta"][:, :draws].astype(np.float64)
    out = {}
    for name, key, scale in (("M_zz", "norm_e_zz", d**2 / 2), ("M_zc", "norm_e_zc", d * dc_norm),
                             ("M_cc", "norm_e_cc", np.full_like(d, dc_norm**2 / 2))):
        n = e[key][:, :draws].astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[name] = np.where((n > floor) & (scale > 0), n / (h * scale), np.nan)
    return out


def finite(v):
    """inf (a diverged envelope) as None, which JSON can carry, in a number or a list of them."""
    if isinstance(v, list):
        return [finite(x) for x in v]
    return None if isinstance(v, float) and not np.isfinite(v) else v


def collect_flow_steps(run, calibration, directions, out, scale_run=None, apriori=None, context_error=None,
                       residuals=None, operator_norms=None, curvature=None):
    """flow_steps.json: per condition and first-order row, the per-step statistics (with W2(P_k, Q_k) on row 1) and
    the record of the a priori bound B = first-order term + context slack + flow slack, per flow step and at the
    endpoint with its bootstrap interval, the n_eff of the first-order term, the paired RMS and whether B dominates
    it. The first-order term is row 0 of run_apriori (Delta c-hat = J_VLM Delta o) where that run holds the condition
    and row 1 (the exact Delta c) otherwise, recorded as bound.context; the slacks need run_operator_norms and the
    (D) constants of run_curvature, and are 0 without them (then B is the first-order prediction, which the figures
    say). Control conditions go to "floors", not to the curves.
    probability_mass.json: for each clean coverage of REGION_COVERAGES the sublevel set A_c and per condition Q(A_c),
    its Clopper-Pearson bound and Theorem 2 at B, at the ends of its interval, at the paired RMS and at the bound
    with the true Delta c."""
    meta = json.loads((run / "conditions.json").read_text())
    sha1 = hashlib.sha1(directions.read_bytes()).hexdigest() if directions.exists() else None
    stale = [cid for cid, m in meta.items() if m["op"] == "direction" and m.get("directions_sha1") != sha1]
    if stale:
        raise SystemExit(f"{', '.join(stale)} used another {directions}; delete them from {run} and rerun")
    clean = np.load(run / "clean.npz")
    z, v = executed(clean["z"]), executed(clean["v"])
    z_action = clean["z"][..., :ACTION_DIM]
    dt = -1.0 / len(v)                                                  # psi_k(z) = z - v / N
    h = 1.0 / len(v)
    calib = executed(np.load(calibration / "clean.npz")["z"])
    a = z[-1]
    reg = regions_from(calib, a)
    np.savez_compressed(out / "region_plane.npz", **region_plane(reg, calib))
    prior = prior_rows(apriori, run)
    curv = curvature_rows(curvature, run)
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
        curve = curvature_row(curvature, curv, m, cond["id"]) if driver == "0" else None
        if curve is not None and not np.isclose(curve["dc_hat_norm"], dc_hat_fro, rtol=1e-3):
            raise SystemExit(f"{cond['id']}: run_curvature and run_apriori disagree on ||Delta c-hat||")
        record = {"du_norm": m["du_norm"], "h": h, "norms": norms, "step_norms": step_ops, "forcing_norm": g,
                  **({} if curve is None else curve)}
        usable = norms is not None and curve is not None
        slack_c, slack_f = context_slack(record), flow_slack(record)
        slack = slack_c + slack_f
        B_steps = exact_B = exact_steps = viol = B_eq46 = None
        constants = None
        if usable:
            constants = constants_summary(record["constants"])
            if g is not None:                   # the form of draft 14's eq. 46, for reference
                B_eq46 = float(first[-1]) + slack_c + flow_slack(record, refined=False)
            if step_ops is not None:            # the same theorem at every flow step k, S on the executed z_k
                B_steps = [float(first[k]) + context_slack(record, k) + flow_slack(record, k) for k in range(len(first))]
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
            error = None if cond["id"] not in errors else {**errors[cond["id"]], "floor": e_c_floor}
            viol = condition_violations(record, {**m, "id": cond["id"]}, error,
                                        None if residuals is None else residuals / f"{cond['id']}.npz", z_action, h)
        lo, hi = rms_interval(delta_hat[driver][-1])
        paired = rms(delta[-1])
        B = float(first[-1]) + slack
        summary[cond["id"]] = {
            "family": cond["family"], "theta": cond["theta"], **{key: m[key] for key in MEASURED if key in m},
            "w2": W2, "paired_rms": paired, "coupling_excess": float(np.sqrt(max(paired**2 - W2**2, 0.0))),
            "rows": rows,
            "bound": {"context": "estimated" if driver == "0" else "exact", "row": driver,
                      "first_order": float(first[-1]), "slack_context": slack_c, "slack_flow": slack_f,
                      "constants": constants, "vlm": None if curve is None else curve["vlm"],
                      "B_exact_context": exact_B,
                      # the measured Delta c = VLM(o') - VLM(o) is the difference of two contexts of norm ~6e3, whose
                      # float32 forward passes differ by ~0.009 whatever the input change (the controls' e_c): the
                      # bound driven by it inherits that relative noise, so it is read only where Delta c clears the
                      # noise twenty times (5% noise)
                      "exact_context_resolved": bool(m.get("dc_fro", 0.0) >= 20 * e_c_floor) if e_c_floor else None,
                      "B": B, "B_eq46": B_eq46, "B_lo": lo + slack, "B_hi": hi + slack,
                      "steps": list(first), "B_steps": B_steps, "B_exact_context_steps": exact_steps,
                      "violations": viol, "n_eff": n_eff(delta_hat[driver][-1]),
                      "dominates_paired_rms": bool(B >= paired)},
            "channels": residual_channels(delta, delta_hat["1"], delta_hat["2"], delta_hat.get("0"))}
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
        for r in q_rows:
            r["B"] = finite(r["B"])
    (out / "flow_steps.json").write_text(json.dumps(
        {"floor": floor, "n": len(a), "floors": floors,
         "constants": {"flavour": "D", "source": "run_curvature: Hessian responses at the clean point along the "
                       "perturbation's own directions; assumed to bound the segment, checked a posteriori",
                       "refutation_tolerance": TOLERANCE},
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


def collect_flow_residuals(run, out):
    """flow_residuals.json: per condition, the per-step rms over draws of the local residuals e^zz, e^cc and e^zc of
    eqs. 67-69, the one-step residual e_k they sum to, and n_eff of each, plus the identity's residual as a check.

    These are the LOCAL one-step terms, unlike the accumulated channels of flow_steps.json, which carry
    sum_l T_{k,l+1} e_l. Rows record which checks produced them and refuse to be mixed."""
    meta = json.loads((run / "conditions.json").read_text())
    checks = {tuple(m.get("checks", [])) for m in meta.values()}
    if len(checks) > 1:
        raise SystemExit(f"{run} mixes rows made with different checks {sorted(checks)}; rerun it with one set")
    rows = {}
    for cid, m in meta.items():
        path = run / f"{cid}.npz"
        if not path.exists():
            print(f"{cid}: no {path.name}, skipped", flush=True)
            continue
        d = np.load(path)
        terms = {key: executed(d[key]) for key in ("e_zz", "e_cc", "e_zc", "e_k")}
        steps = [{"k": k + 1,
                  **{key: rms(x[k]) for key, x in terms.items()},
                  **{f"n_eff_{key}": n_eff(x[k]) for key, x in terms.items()}}
                 for k in range(len(terms["e_k"]))]
        gap = max(rms(terms["e_zz"][k] + terms["e_cc"][k] + terms["e_zc"][k] - terms["e_k"][k])
                  for k in range(len(terms["e_k"])))
        rows[cid] = {"family": m["family"], "theta": m["theta"], "du_norm": m["du_norm"], "dc_fro": m["dc_fro"],
                     "steps": steps, "identity_gap": gap}
    (out / "flow_residuals.json").write_text(json.dumps(
        {"checks": sorted(checks)[0] if checks else [], "rows": rows}, indent=1))


def collect_patch_heatmaps(run, out):
    patches, directions = np.load(run / "patches.npz"), np.load(run / "directions.npz")
    np.savez_compressed(out / "patch_heatmaps.npz", score=patches["score"], images=patches["images"],
                        **{k: directions[k] for k in directions.files})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("data/figures"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for stale in ("calibration.json", "curvature.json", "violations.json"):     # of the calibrated-constant era
        (args.out / stale).unlink(missing_ok=True)
    collect_perturbation_scale(args.results / "perturbation_scale", args.out)
    collect_fields(args.results / "fields", args.out)
    collect_flow_steps(args.results / "flow_steps", args.results / "calibration",
                       args.results / "patches" / "directions.npz", args.out,
                       args.results / "perturbation_scale", args.results / "apriori",
                       args.results / "context_error" / "context_error.json", args.results / "flow_residuals",
                       args.results / "operator_norms" / "norms.npz", args.results / "curvature")
    collect_patch_heatmaps(args.results / "patches", args.out)
    if (args.results / "flow_residuals" / "conditions.json").exists():
        collect_flow_residuals(args.results / "flow_residuals", args.out)
    gain = args.results / "state_gain" / "gain.npz"
    run_json = args.results / "state_gain" / "run.json"
    if gain.exists() and run_json.exists() and "clean" in json.loads(run_json.read_text()):
        np.savez_compressed(args.out / "state_gain.npz", norm=np.load(gain)["norm"])
    elif gain.exists():
        print(f"{gain}: written before the gain was measured in the executed coordinates S, skipped; delete it and rerun run_state_gain", flush=True)
    for name in ("examples.npz", "examples.json"):              # run_input_examples: the perturbation_examples figure
        if (args.results / "input_examples" / name).exists():
            shutil.copy(args.results / "input_examples" / name, args.out / f"input_{name}")


if __name__ == "__main__":
    main()
