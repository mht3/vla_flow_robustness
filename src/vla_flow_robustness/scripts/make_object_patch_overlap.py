"""Theorem 1 + Corollary 1 for run_object_patch_examples' object patch, drawn as the context region-overlap figure:
one row, a panel per bounded level (CPU, about a minute).

    python -m vla_flow_robustness.scripts.make_object_patch_overlap \
        --results results/pi05_libero_finetuned/spatial_t0_step20 --fig figures/pi05_libero_finetuned/spatial_t0_step20

As make_context_mass.write_family_overlaps does for the image families: the region A_0.95 is a kernel density on the
leading OVERLAP_PCS components of the pooled clean sample (run_context_shift's 512 seed-0 and run_context_mass's 1536
seed-4 chunks); Q-hat and Theorem 1 + Corollary 1 are make_context_mass.mass_rows' with that region, from
run_object_patch_mass' clouds and first-order displacements and run_object_patch_bound's B and T3 (m = E[delta],
b = the residual RMS about m, scaled by (n + 1) / (n - 1), + T3). Each panel draws the clean and perturbed clouds
(512 seed-0 draws each) over A_0.95's shadow on PC1-PC2, and Theorem 1's predicted translation m, projected, as an
arrow from the clean mean. A certificate of 0 is written as vacuous. Checks: rms(delta) reproduces the bound run's T1
to 1e-4, and cos(m, measured mean shift) is printed (m's sign and coordinate order, which the T1 gate cannot see).
Writes <results>/<examples run>/mass/rows.json and context_region_overlap_object_patch_noise_<size>x<size>_<levels>.pdf.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ..plotting import region_overlap
from ..robustness_bound.flow_deviation import rms
from ..robustness_bound.region import kde_nd_shadow
from ..robustness_bound.transport import executed
from .collect_figure_data import regions_from
from .make_context_mass import COVERAGES, OVERLAP_COVERAGE, OVERLAP_PCS, jsonl, mass_rows
from .run_object_patch_examples import out_name


def title_of(_, r):
    """||Delta c||_F, the Monte Carlo Q-hat and Theorem 1 + Corollary 1, floored to a whole percent (a lower bound
    rounded up would claim more than it certifies); 0 is the absence of a certificate, not a result, and says so."""
    cert = r["thm1_cor1"]
    return [fr"$\|\Delta c\|_F = {r['dc_fro']:.3g}$", fr"$\hat Q(A_\tau) = {100 * r['Q']:.1f}\%$",
            "Theorem 1 + Corollary 1: not computed" if cert is None
            else "Theorem 1 + Corollary 1: vacuous" if cert <= 0
            else fr"Theorem 1 + Corollary 1 $\geq {np.floor(100 * cert):.0f}\%$"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True, help="the frame's results folder")
    ap.add_argument("--fig", type=Path, required=True)
    ap.add_argument("--size", type=int, default=28, help="the examples run's patch side in pixels")
    args = ap.parse_args()
    patch_dir = args.results / out_name(args.size)
    bound = {r["id"]: r for r in jsonl(patch_dir / "bound" / "conditions.jsonl")}
    ids = sorted(bound, key=lambda c: bound[c]["target_dc"])
    saved = {cid: np.load(patch_dir / "mass" / f"{cid}.npz") for cid in ids}
    clouds = {cid: s["a"].astype(np.float64) for cid, s in saved.items()}
    delta = {cid: s["delta"].astype(np.float64) for cid, s in saved.items()}
    for cid in delta:                    # the displacements belong to this bound run
        if abs(rms(delta[cid]) / bound[cid]["T1"] - 1) > 1e-4:
            raise SystemExit(f"{cid}: the saved delta does not reproduce the bound run's T1")

    calib = executed(np.load(args.results / "calibration" / "clean.npz")["z"])
    clean_paired = np.load(args.results / "context_shift" / "clouds" / "clean.npz")["a"].astype(np.float64)
    clean = np.vstack([clean_paired, np.load(args.results / "context_mass" / "clouds" / "clean.npz")["a"]])
    family = out_name(args.size)[8:]
    measured = {cid: {"id": cid, "family": family, "k": r["k"], "dc_fro": r["dc_fro"], "du_norm": r["du_norm"],
                      "w2": r["w2"]} for cid, r in bound.items()}
    bounds = {cid: {"B_known": r["B"], "T3_known": r["T3"], "diverged_known": r["diverged"]}
              for cid, r in bound.items()}
    reg = regions_from(calib, clean, k=OVERLAP_PCS, density="kde_nd", coverages=COVERAGES)
    g = reg[OVERLAP_COVERAGE]
    rows = {r["id"]: r for r in mass_rows(reg, clean, clouds, measured, bounds, delta)[OVERLAP_COVERAGE]}
    print(f"region: {OVERLAP_PCS} components, level {g['c']:.4g}, clean P-hat(A) {g['P_A']:.4f}")
    for cid, r in rows.items():
        m = delta[cid].mean(0)
        shift = (clouds[cid][: len(clean_paired)] - clean_paired).mean(0)
        r["cos_m_shift"] = float(np.dot(m, shift) / (np.linalg.norm(m) * np.linalg.norm(shift) + 1e-300))

        def pct(v):
            return "--" if v is None else f"{np.floor(1000 * max(v, 0.0)) / 10:.1f}%"

        print(f"{cid}  ||Delta c||_F {r['dc_fro']:.1f}  Q-hat {100 * r['Q']:.1f}% (CP {100 * r['Q_cp']:.1f}%)  "
              f"Thm 1 + Cor 1 {pct(r['thm1_cor1'])} (||m|| {r['m_norm']:.3g}, b {r['b']:.3g})  "
              f"Thm 1 + Thm 2 {pct(r['thm1_thm2'])}  measured W2 + Cor 1 {pct(r['w2_cor1'])}  "
              f"cos(m, measured mean shift) {r['cos_m_shift']:.4f}")
    (patch_dir / "mass" / "rows.json").write_text(json.dumps(list(rows.values()), indent=1))

    def project(a):
        return (np.asarray(a, dtype=np.float64) - reg["mu"]) @ reg["components"].T

    pc_clean = project(clean_paired)
    pcs = {cid: project(clouds[cid][: len(clean_paired)]) for cid in rows}
    start = pc_clean[:, :2].mean(0)
    shifts = {cid: (*start, *(delta[cid].mean(0) @ reg["components"].T)[:2]) for cid in rows}
    everything = np.vstack([pc_clean[:, :2], *(v[:, :2] for v in pcs.values())])
    lo, hi = everything.min(0), everything.max(0)
    # the shadow of a 5-component region is wider than the clouds: its grid spans them with room on every side
    axes = [np.linspace(lo[i] - 0.6 * (hi[i] - lo[i]), hi[i] + 0.6 * (hi[i] - lo[i]), 140) for i in (0, 1)]
    shadow = kde_nd_shadow(reg["density"], *axes)
    name = f"context_region_overlap_{family}_" + "_".join(f"{r['dc_fro']:.0f}" for r in rows.values())
    region_overlap.plot_families(pc_clean, pcs, rows, (*axes, shadow, g["c"]), args.fig, name, families=list(rows),
                                 n_total=len(clean), pcs=OVERLAP_PCS, layout=(1, len(rows)), title_of=title_of,
                                 shifts=shifts, perturbed_label=fr"perturbed $Q$, same noise ({len(clean_paired)} of "
                                                                fr"{len(clean)} shown)")
    print(f"wrote {args.fig / name}.pdf", flush=True)


if __name__ == "__main__":
    main()
