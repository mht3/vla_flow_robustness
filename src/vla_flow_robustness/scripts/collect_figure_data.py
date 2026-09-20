"""Full GPU results -> the compact data behind every figure (CPU, about a minute).

    python -m vla_flow_robustness.scripts.collect_figure_data --results results --out data/figures

    dose.json            per condition: level, ||Delta o|| (absolute, relative to ||o||), ||Delta c|| (Frobenius,
                         relative Frobenius, largest per-layer spectral norm), paired RMS, W2, the patch of a
                         patch direction; the unpaired floor
    dose_clouds.npz      final executed chunks (Pi z_N) of the clean cloud and every dose condition
    camera_inputs/       the clean and perturbed camera images shown in the camera_inputs figures
    flow_fields.npz      plane basis, velocity grids and clouds (executed coordinates only)
    flow_steps.json      per condition: ||Delta o||, ||Delta c||, W2 and, per first-order row 1-3, per flow step k the
                         rms of Pi delta_k, Pi delta_hat_k, the accumulated residual, Pi phi_k; B and rho
    probability_mass.json  the clean region A (a_bar, R from results/calibration) and per condition Q(A), its
                         Clopper-Pearson lower bound, the Wasserstein-Markov bound (eq. 44) with the row-1 B and its
                         first-order prediction (B-hat = the first-order term alone), and the first-order prediction
                         of the envelope (eq. 47, b_N = 0): the share of Pi(z_N + delta_hat_N) inside A
    patch_heatmaps.npz   patch scores s(R) [cameras, 16, 16], the clean camera inputs, the worst and random directions
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from ..frame_analysis.conditions import CAMERA_INPUT_IDS, FIELD_ROWS, FLOW_STEPS
from ..robustness_bound.flow_deviation import bound, forcing, prediction_error, residual_channels, step_statistics
from ..robustness_bound.region import clean_region, cp_lower, residual_envelope_bound, wasserstein_mass_bound
from ..robustness_bound.transport import ACTION_DIM, N_EXEC, executed, paired_rms, w2

FAMILIES = {"aug_brightness_both": "brightness", "aug_noise_both": "noise", "cam_wrist_yaw": "wrist_yaw",
            "patch_worst": "patch_worst", "patch_random": "patch_random"}
MEASURED = ("du_norm", "du_rel", "dc_fro", "dc_fro_rel", "dc_op", "patch")      # "patch": patch directions only
N_PLANE = N_EXEC * ACTION_DIM
ROWS = ("1", "2", "3")                          # first-order rows of frame_analysis/flow_steps
REGION_COVERAGE, REGION_ALPHA, MASS_ALPHA = 0.9, 0.003, 0.05


def final_executed(run, name):
    return executed(np.load(run / "clouds" / f"{name}.npz")["z"])


def collect_dose(run, out):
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
    (out / "dose.json").write_text(json.dumps({"floor": floor, "rows": rows}, indent=1))
    np.savez_compressed(out / "dose_clouds.npz", **clouds)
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


def collect_flow_steps(run, calibration, directions, out):
    """flow_steps.json: per condition and first-order row, the per-step statistics and the endpoint bound;
    probability_mass.json: the clean region A and, per condition, Q(A), its Clopper-Pearson bound, eq. 44 with the
    row-1 B (wasserstein) and with B-hat (wasserstein_first_order), and eq. 47 with b_N = 0 (envelope_first_order)."""
    meta = json.loads((run / "conditions.json").read_text())
    sha1 = hashlib.sha1(directions.read_bytes()).hexdigest() if directions.exists() else None
    stale = [cid for cid, m in meta.items() if m["op"] == "direction" and m.get("directions_sha1") != sha1]
    if stale:
        raise SystemExit(f"{', '.join(stale)} used another {directions}; delete them from {run} and rerun")
    clean = np.load(run / "clean.npz")
    z, v = executed(clean["z"]), executed(clean["v"])
    dt = -1.0 / len(v)                                                  # psi_k(z) = z - v / N
    region = clean_region(executed(np.load(calibration / "clean.npz")["z"]), REGION_COVERAGE, REGION_ALPHA)
    a_bar, R = region["a_bar"], region["R"]
    a = z[-1]
    r_clean = np.linalg.norm(a - a_bar, axis=1)
    summary, mass = {}, []
    for cond in FLOW_STEPS:
        if cond["id"] not in meta:
            continue
        m, pert = meta[cond["id"]], np.load(run / f"{cond['id']}.npz")
        z_prime = executed(pert["z_prime"])
        a_prime, delta = z_prime[-1], z_prime - z
        phi = forcing(v, executed(pert["v_prime"]), dt)
        W2 = w2(a, a_prime)
        delta_hat = {r: executed(pert[f"delta_hat_{r}"]) for r in ROWS}
        rows = {r: {"steps": step_statistics(delta, d, phi),
                    "endpoint": {**bound(d[-1], delta[-1], W2), **prediction_error(d[-1], delta[-1])}}
                for r, d in delta_hat.items()}
        summary[cond["id"]] = {"family": cond["family"], "theta": cond["theta"],
                               **{key: m[key] for key in MEASURED if key in m}, "w2": W2, "rows": rows,
                               "channels": residual_channels(delta, delta_hat["1"], delta_hat["2"])}
        inside = int(np.sum(np.linalg.norm(a_prime - a_bar, axis=1) <= R))
        theorem = rows["1"]["endpoint"]
        mass.append({"id": cond["id"], "family": cond["family"], "theta": cond["theta"], "du_norm": m["du_norm"],
                     "Q": inside / len(a), "Q_cp": cp_lower(inside, len(a), MASS_ALPHA),
                     "wasserstein": wasserstein_mass_bound(r_clean, R, theorem["B"]),
                     "wasserstein_first_order": wasserstein_mass_bound(r_clean, R, theorem["first_order"]),
                     "envelope_first_order": residual_envelope_bound(a + delta_hat["1"][-1], a_bar, R)})
    (out / "flow_steps.json").write_text(json.dumps(summary, indent=1))
    (out / "probability_mass.json").write_text(json.dumps(
        {"R": R, "k": region["k"], "n_calibration": region["n"], "n": len(a),
         "P_A": float(np.mean(r_clean <= R)), "alpha": MASS_ALPHA, "rows": mass}, indent=1))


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
    collect_dose(args.results / "dose", args.out)
    collect_fields(args.results / "fields", args.out)
    collect_flow_steps(args.results / "flow_steps", args.results / "calibration",
                       args.results / "patches" / "directions.npz", args.out)
    collect_patch_heatmaps(args.results / "patches", args.out)


if __name__ == "__main__":
    main()
