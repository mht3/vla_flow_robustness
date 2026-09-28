"""run_context_shift + run_context_mass + run_context_bound + run_context_translation -> Theorem 2 and Corollary 1
against ||Delta c||_F (CPU, about a minute).

    python -m vla_flow_robustness.scripts.make_context_mass \
        --results results/pi05_libero_finetuned/spatial_t0_step20 \
        --fig figures/pi05_libero_finetuned/spatial_t0_step20 --table tables/pi05_libero_finetuned/spatial_t0_step20

The clean region A_τ is collect_figure_data.regions_from's: a kernel density on the leading REGION_PCS principal
components of the clean executed chunk, fitted to the first half of the calibration draws (seed 3), with the level c
of each coverage read on the second half. The clean sample that P-hat(A_τ) and Theorem 2's margins d_i are read from
is the clean clouds of run_context_shift (seed 0) and run_context_mass (seed 4); Q-hat(A_τ) is counted on the
perturbed clouds of both at each matched point: 2048 draws of each once run_context_mass is complete, 512 before
(a condition run_context_mass has not reached yet keeps its 512). Per condition:

    Q, Q_cp     the Monte Carlo share of perturbed chunks inside A_τ, and its one-sided 95% Clopper-Pearson bound;
    thm1_thm2   Theorem 2 at Theorem 1's B with the context change known (run_context_bound's B_known; a diverged
                envelope is an infinite budget and certifies 0; None where run_context_bound has not reached it);
    thm1_cor1   Corollary 1 (probability bound after translation) with Theorem 1's translation and residual budget:
                m = E[delta], the mean of the executed first-order displacement delta = sum_l S T_{N,l+1} J^c_l Dc
                on the T1 draws (run_context_translation), and b = (E ||delta - m||^2)^(1/2) + T3; Theorem 2's sup
                over lambda read on the margins d(a + m) of the translated clean samples. The draws that give m also
                measure the residual about it, which reads (n - 1) / (n + 1) of its expected value for a new draw
                about the sample mean m-hat; the residual's square is scaled by (n + 1) / (n - 1) to undo that (n = 128: +0.8% on the RMS).
                None where run_context_translation has not reached the point;
    w2_thm2     Theorem 2 at the measured W2 (not drawn; a diagnostic): the empirical W2 by optimal assignment between
                the same pooled clean and perturbed samples the margins and Q-hat are read on, so on the empirical
                measures it can never exceed Q-hat; w2_512 keeps run_context_shift's 512-draw value.

The certificates are plug-in values on the clean sample's margins, with no confidence band; Q-hat carries its
Clopper-Pearson bound.

Theorem 1's T3 and B (and so Corollary 1's b) come by default from run_context_curvature's predicted-segment run
(curvature along [delta-hat_k; Delta c], 16 draws, 5 s-points): with it, no certificate reads anything of Q's action
distribution -- Q-hat and the measured-budget figure are the only things drawn from Q, as the ground truth they
are. --curvature realized uses run_context_bound's realized-segment constant (a posteriori, the best case) instead.
The outputs that read Theorem 1 go to <--fig>/<make_context_bound.CURVATURE_DIRS[curvature]> (and the same under
--table), under the same names for both estimates; the measured-budget figure and table, which do not read it, stay
in --fig / --table.

Writes context_mass.json (collect_figure_data's probability_mass.json layout) and the table
context_mass_points_<q>.{md,tex,csv} at the --at levels to --table, and context_mass_<q>.{pdf,png} and
context_region_overlap_<q>.{pdf,png} (one family, --overlap sizes) to --fig.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ..plotting import context_mass, region_overlap
from ..plotting.style import MAIN_SCALE
from ..robustness_bound.region import cp_lower, kde_nd_shadow, margin, mass_bound
from ..robustness_bound.transport import executed, w2
from .collect_figure_data import MASS_ALPHA, REGION_COVERAGES, REGION_PCS, region_nll, regions_from
from .make_context_bound import CURVATURE_DIRS, PREDICTED_RUN, TUBE_RUN, frame_targets, snap, use_predicted_curvature
from .make_context_shift import plotted, sig3

COVERAGES = (*REGION_COVERAGES, 0.99)       # the paper's regions, and a 99% set (7-9 grid cells from its edge)

# the matched grid points of spatial_t0_step20 near 10, 30, 100 and 250, where the certificates part ways
AT = (11.808419628650704, 32.82710463003262, 91.25863501250369, 253.69676826889005)
# the paper table: two matched ||Delta c||_F levels, one column group each
# (91 where both certificates hold, 180 where Theorem 2 has gone and Corollary 1 still certifies, 254 where it breaks,
# 502 where only the measured budget still certifies)
CERT_LEVELS = (91.25863501250369, 180.4269, 253.69676826889005, 501.6)
# context_shift_matched's order: the largest context-to-action gain first
CERT_FAMILIES = (("zoom", "Zoom"), ("contrast", "Contrast"), ("brightness", "Brightness"),
                 ("saturation", "Saturation"), ("gaussian_blur", "Gaussian blur"), ("noise", "Pixel noise"))
OVERLAP_FAMILY = "zoom"
OVERLAP_K = (17, 20, 22)                        # matched grid points 32.8, 91.3 and 180
# The region-overlap figures (the user's design, 2026-09-25): at the plotted levels nearest these ||Delta c||_F, every
# family on PC1-PC2, with A_0.95 from a kernel density on the leading OVERLAP_PCS components (spatial_t0_step20: 64%
# of the clean executed chunk's variance, against 51% for the three of the other figures), membership and margins
# in those components: the exact estimate and its closed-form margin bound (region.kde_nd_margin).
OVERLAP_LEVELS = (10.0, 100.0)
OVERLAP_PCS = 5
OVERLAP_COVERAGE = 0.95


def jsonl(path):
    """The rows of a .jsonl log, skipping a torn last line of a run still writing it."""
    rows = []
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def load(results):
    """(calib, clean, clean_paired, clouds, measured, bounds, delta): the calibration chunks, the clean sample of both
    runs, the seed-0 clean cloud alone, per condition id the perturbed sample of both runs, the conditions of
    run_context_shift and run_context_bound by id, and run_context_translation's first-order displacements by id."""
    shift, mass = results / "context_shift", results / "context_mass"
    calib = executed(np.load(results / "calibration" / "clean.npz")["z"])
    clean_paired = np.load(shift / "clouds" / "clean.npz")["a"].astype(np.float64)
    extra = mass / "clouds" / "clean.npz"
    clean = np.vstack([clean_paired, np.load(extra)["a"]]) if extra.exists() else clean_paired
    measured = {r["id"]: r for r in plotted(r for r in jsonl(shift / "conditions.jsonl") if not r["control"])}
    more = {r["id"] for r in jsonl(mass / "conditions.jsonl")}
    clouds = {}
    for cid in measured:
        a = np.load(shift / "clouds" / f"{cid}.npz")["a"].astype(np.float64)
        clouds[cid] = np.vstack([a, np.load(mass / "clouds" / f"{cid}.npz")["a"]]) if cid in more else a
    bounds = {r["id"]: r for r in jsonl(results / "context_bound" / "conditions.jsonl")}
    translation = results / "context_translation"
    delta = {r["id"]: np.load(translation / "delta" / f"{r['id']}.npz")["delta"].astype(np.float64)
             for r in jsonl(translation / "conditions.jsonl") if r["id"] in measured}     # the plotted levels
    return calib, clean, clean_paired, clouds, measured, bounds, delta


def thm1_budget(b):
    """Theorem 1's B for a run_context_bound row: inf where the envelope diverged, None where it was not run."""
    if b is None or "B_known" not in b:
        return None
    if b.get("diverged_known"):
        return float("inf")
    return None if b["B_known"] is None else float(b["B_known"])


def translation(delta, bound):
    """(m, b): Corollary 1's translation and residual budget from Theorem 1's per-draw displacements delta [n, 70]
    and its bound row (b = inf where the envelope diverged, None where T3 is not computed)."""
    n = len(delta)
    m = delta.mean(0)
    residual = np.sqrt(np.mean(np.sum((delta - m) ** 2, axis=1)) * (n + 1) / (n - 1))
    if bound.get("diverged_known"):
        return m, float("inf")
    return m, None if bound.get("T3_known") is None else float(residual + bound["T3_known"])


def region_margin(reg, c, a):
    """d(a) of the region at level c, for chunks a in the executed coordinates."""
    return margin(reg["density"], c, (np.asarray(a, dtype=np.float64) - reg["mu"]) @ reg["components"].T)


def mass_rows(reg, clean, clouds, measured, bounds, delta):
    """Per coverage, one row per condition. The pooled clean and perturbed samples are both stacked seed 0 then
    seed 4, so row i of each shares its flow noise and clean[:n] is the perturbed cloud's paired clean sample."""
    rows = {q: [] for q in COVERAGES}
    for cid, m in measured.items():
        f_prime = region_nll(reg, clouds[cid])
        budget = thm1_budget(bounds.get(cid))
        w2_pooled = w2(clean[: len(clouds[cid])], clouds[cid])
        shift, b = translation(delta[cid], bounds[cid]) if cid in delta and cid in bounds else (None, None)
        # the measured budget for Corollary 1: the Monte Carlo mean shift, and W2(P, Q - m) = the W2 of the centred
        # clouds (= (W2^2 - ||m||^2)^(1/2) exactly), on the same paired draws as Q-hat and the margins
        c0, cl = clean[: len(clouds[cid])], clouds[cid]
        m_meas = cl.mean(0) - c0.mean(0)
        rho_meas = w2(c0 - c0.mean(0), cl - cl.mean(0))
        for q in COVERAGES:
            g = reg[q]
            inside = int(np.sum(f_prime <= g["c"]))
            rows[q].append({"id": cid, "family": f"ray_{m['family']}", "k": m["k"], "dc_fro": m["dc_fro"],
                            "du_norm": m["du_norm"], "w2": w2_pooled, "w2_512": m["w2"], "n": len(f_prime),
                            "B": budget if budget is None or np.isfinite(budget) else None,
                            "diverged": budget == float("inf"),
                            "Q": inside / len(f_prime), "Q_cp": cp_lower(inside, len(f_prime), MASS_ALPHA),
                            "thm1_thm2": None if budget is None else float(mass_bound(g["d"], budget)),
                            "m_norm": None if shift is None else float(np.linalg.norm(shift)),
                            "b": None if b is None or not np.isfinite(b) else b,
                            "thm1_cor1": None if shift is None or b is None else float(
                                mass_bound(region_margin(reg, g["c"], clean + shift), b)),
                            "w2_thm2": float(mass_bound(g["d"], w2_pooled)),
                            "m_meas_norm": float(np.linalg.norm(m_meas)), "rho_meas": rho_meas,
                            "w2_cor1": float(mass_bound(region_margin(reg, g["c"], c0 + m_meas), rho_meas))})
    return rows


def overlap(reg, clean, clouds, ids, coverage, pair=(0, 1)):
    """collect_figure_data.region_overlap's layout for the context clouds: the region's shadow on the plane of
    `pair`, the drawn clean cloud and each perturbed cloud in the region's principal components."""
    dens, g = reg["density"], reg[coverage]
    other = tuple(i for i in range(dens["grid_f"].ndim) if i not in pair)

    def project(x):
        return (np.asarray(x, dtype=np.float64) - reg["mu"]) @ reg["components"].T

    ov = {"pair": np.array(pair), "coverage": float(coverage), "c": float(g["c"]), "P_A": float(g["P_A"]),
          "axis_0": dens["axes"][pair[0]], "axis_1": dens["axes"][pair[1]],
          "outline": dens["grid_f"].min(axis=other) if other else dens["grid_f"], "clean": project(clean),
          "ids": np.array(list(ids))}
    for cid in ids:
        ov[f"pts_{cid}"] = project(clouds[cid][: len(clean)])       # the draws on the clean cloud's noise
    return ov


def write_family_overlaps(results, calib, clean, clean_paired, clouds, measured, bounds, delta, fig,
                          families=MAIN_SCALE):
    """context_region_overlap_<level>.pdf at each OVERLAP_LEVELS point: the six families at one matched ||Delta c||_F
    on PC1-PC2, A_0.95 from the exact kernel density on the leading OVERLAP_PCS components; Q-hat and Theorem 1 +
    Corollary 1 are mass_rows' own, with that region."""
    reg = regions_from(calib, clean, k=OVERLAP_PCS, density="kde_nd", coverages=COVERAGES)
    g = reg[OVERLAP_COVERAGE]
    print(f"overlap region: {OVERLAP_PCS} components, level {g['c']:.4g}, clean P-hat(A) {g['P_A']:.4f}")

    def project(a):
        return (np.asarray(a, dtype=np.float64) - reg["mu"]) @ reg["components"].T

    for lv in snap(OVERLAP_LEVELS, frame_targets(results)):
        at = {f: min((m for m in measured.values() if f"ray_{m['family']}" == f),
                     key=lambda m: abs(np.log(m["dc_fro"] / lv))) for f in families}
        rows = {r["family"]: r for r in mass_rows(reg, clean, clouds, {m["id"]: m for m in at.values()}, bounds,
                                                   delta)[OVERLAP_COVERAGE]}
        pc_clean = project(clean_paired)
        pcs = {f: project(clouds[at[f]["id"]][: len(clean_paired)]) for f in families}
        everything = np.vstack([pc_clean[:, :2], *(v[:, :2] for v in pcs.values())])
        lo, hi = everything.min(0), everything.max(0)
        # the shadow of a 5-component region is wider than the clouds: its grid spans them with room on every side
        axes = [np.linspace(lo[i] - 0.6 * (hi[i] - lo[i]), hi[i] + 0.6 * (hi[i] - lo[i]), 140) for i in (0, 1)]
        shadow = kde_nd_shadow(reg["density"], *axes)
        region_overlap.plot_families(pc_clean, pcs, rows, (*axes, shadow, g["c"]), fig,
                                     f"context_region_overlap_{lv:.0f}", families, n_total=len(clean),
                                     pcs=OVERLAP_PCS)
        for f in families:
            r = rows[f]
            print(f"  ||dc||_F ~ {lv:.3g}  {f:18} Q-hat {100 * r['Q']:5.1f}%  Thm 1 + Cor 1 "
                  f"{'--' if r['thm1_cor1'] is None else f'{100 * r['thm1_cor1']:5.1f}%'}")


CURVATURE_NOTE = {"tube": "T3 with the tube constant M-bar, the sup of the curvature over every delta_k within r_k "
                          "of the first-order prediction (projected gradient ascent, 5 s-points)",
                  "realized": "T3 on 16, its curvature constants M along the realized segment: a posteriori, the "
                              "best case",
                  "predicted": "T3 on 16, its curvature constants M along the predicted segment [delta-hat_k; Delta c], "
                               "5 s-points: nothing perturbed passes through the flow"}


CURVATURE_SHORT = {"tube": "the tube curvature constant (every delta_k within r_k of the first-order prediction)",
                   "realized": "the curvature constants along the realized segment (a posteriori, the best case)",
                   "predicted": "the curvature constants along the first-order predicted segment (no perturbed state "
                                "passes through the flow)"}


def pct(v):
    return "not computed" if v is None else ("vacuous" if v <= 0 else f"{np.floor(1000 * v) / 10:.1f}%")


def write_points(rows, at, out, coverage, suffix="", curvature="realized"):
    """Per family and --at level: ||Delta c||_F, the measured W2, Theorem 1's B, Corollary 1's ||m|| and b, Q-hat
    (Clopper-Pearson) and both certificates."""
    head = ["family", "‖Δc‖_F", "measured W2", "Theorem 1 B", "‖m‖", "b", "Q̂(A_τ) (95% CP lower)",
            "Theorem 1 + Theorem 2", "Theorem 1 + Corollary 1"]
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    tex = [r"\begin{tabular}{l r rrrr rrr}", r"\toprule",
           r"family & $\|\Delta c\|_F$ & $W_2$ & $B$ & $\|m\|$ & $b$ & $\hat Q(A_\tau)$ & Thm.~1 + Thm.~2 & "
           r"Thm.~1 + Cor.~1 \\", r"\midrule"]
    csv = ["family,dc_fro,w2,w2_512,B_known,diverged,m_norm,b,Q,Q_cp,thm1_thm2,thm1_cor1,w2_thm2,n"]
    for f in sorted({r["family"] for r in rows}):
        for lv in at:
            r = min((r for r in rows if r["family"] == f), key=lambda r: abs(np.log(r["dc_fro"] / lv)))
            b = "diverged" if r["diverged"] else ("not computed" if r["B"] is None else sig3(r["B"]))
            cells = [f[4:], sig3(r["dc_fro"]), sig3(r["w2"]), b,
                     "not computed" if r["m_norm"] is None else sig3(r["m_norm"]),
                     "diverged" if r["diverged"] else ("not computed" if r["b"] is None else sig3(r["b"])),
                     f"{100 * r['Q']:.1f}% ({100 * r['Q_cp']:.1f}%)", pct(r["thm1_thm2"]), pct(r["thm1_cor1"])]
            md.append("| " + " | ".join(cells) + " |")
            tex.append(" & ".join(c.replace("%", r"\%").replace("_", r"\_") for c in cells) + r" \\")
            csv.append(",".join("" if v is None else str(v) for v in (
                f[4:], r["dc_fro"], r["w2"], r["w2_512"], r["B"], r["diverged"], r["m_norm"], r["b"], r["Q"],
                r["Q_cp"], r["thm1_thm2"], r["thm1_cor1"], r["w2_thm2"], r["n"])))
    tex += [r"\bottomrule", r"\end{tabular}"]
    note = (f"Clean region A_τ at coverage {coverage:g}. Q̂(A_τ) is the Monte Carlo share of perturbed executed "
            "chunks in A_τ, with its one-sided 95% Clopper-Pearson lower bound. Theorem 1 + Theorem 2 reads Theorem 2 "
            "at Theorem 1's bound B with the context change known. Theorem 1 + Corollary 1 reads Corollary 1 at "
            "Theorem 1's predicted translation m (the mean first-order displacement) and residual budget b (its "
            "spread about m plus the nonlinear term T3). Both are plug-in values: B, m and b are Monte Carlo "
            f"estimates (T1, m and the spread on 128 draws, {CURVATURE_NOTE[curvature]}) and Theorem 2 is read on "
            "the clean sample's "
            "margins; no confidence band. 'vacuous' marks a certificate of 0, 'diverged' an envelope that diverged "
            "(certificate 0), 'not computed' a point not yet run.")
    md += ["", note]
    stem = f"context_mass_points_{coverage:g}{suffix}"
    (out / f"{stem}.md").write_text("\n".join(md) + "\n")
    (out / f"{stem}.tex").write_text("\n".join(tex + ["% " + note]) + "\n")
    (out / f"{stem}.csv").write_text("\n".join(csv) + "\n")
    return md


CERT_THEOREM1 = (("thm1_thm2", "Thm 1 + Thm 2", r"Thm.~1 + Thm.~2"), ("thm1_cor1", "Thm 1 + Cor 1", r"Thm.~1 + Cor.~1"))
CERT_MEASURED = (("w2_thm2", "Measured W2 + Thm 2", r"Meas.~$W_2$ + Thm.~2"),
                 ("w2_cor1", "Measured W2 + Cor 1", r"Meas.~$W_2$ + Cor.~1"))
CERT_MAIN = (*CERT_THEOREM1, CERT_MEASURED[1])      # the paper table: Theorem 1's two, and Corollary 1 at the measured


def write_certificates(rows, out, coverage, suffix="", curvature="realized", certs=CERT_MAIN, stem=None,
                       cert_levels=CERT_LEVELS):
    """The paper table, laid out as context_shift_matched: one block per `cert_levels` matched ||Delta c||_F
    (CERT_LEVELS on the frame's grid), a row per family (CERT_FAMILIES) with its measured ||Delta c||_F, Q-hat and
    the certificates `certs` ((row key, markdown label, TeX label)), as percentages (a certificate is floored to 0.1%,
    since it is a lower bound; 0.0% where it certifies nothing)."""
    def at(f, lv):
        return min((r for r in rows if r["family"] == f"ray_{f}"), key=lambda r: abs(np.log(r["dc_fro"] / lv)))

    def cert(v):
        return "--" if v is None else f"{np.floor(1000 * max(v, 0.0)) / 10:.1f}%"

    keys = [c[0] for c in certs]
    n = 3 + len(certs)
    md = ["| perturbation | ‖Δc‖_F | Q̂(A_τ) | " + " | ".join(c[1] for c in certs) + " |", "|---" * n + "|"]
    tex = [r"\begin{tabular}{@{}l" + "r" * (n - 1) + "@{}}", r"    \toprule", "    Perturbation",
           r"    & $\|\Delta c\|_F$", r"    & $\hat Q(A_\tau)$"] + [f"    & {c[2]}" for c in certs[:-1]] + \
          [f"    & {certs[-1][2]} \\\\", r"    \midrule", ""]
    csv = ["level,family,dc_fro,Q," + ",".join(keys)]
    name_w = max(len(name) for _, name in CERT_FAMILIES) + 1
    for i, lv in enumerate(cert_levels):
        block = [(name, at(f, lv)) for f, name in CERT_FAMILIES]
        cells = [[name, sig3(r["dc_fro"]), f"{100 * r['Q']:.1f}%", *(cert(r[k]) for k in keys)] for name, r in block]
        tcells = [[c.replace("%", r"\%") for c in row] for row in cells]
        width = [max(len(row[j]) for row in tcells) for j in range(n)]
        md.append(f"| **‖Δc‖_F ≈ {sig3(lv)}** |" + " |" * (n - 1))
        md += ["| " + " | ".join(row) + " |" for row in cells]
        tex += [rf"    \multicolumn{{{n}}}{{@{{}}l}}{{\textbf{{Matched context magnitude $\approx {sig3(lv)}$}}}} \\",
                r"    \addlinespace[3pt]"]
        tex += ["    " + row[0].ljust(name_w) + " & " + row[1].rjust(width[1]) + " & "
                + " & ".join(row[j].ljust(width[j]) for j in range(2, n)) + r" \\" for row in tcells]
        tex += [r"    \bottomrule", r"\end{tabular}"] if i == len(cert_levels) - 1 else [r"    \midrule", ""]
        csv += [f"{lv:.6g},{f}," + ",".join("" if v is None else f"{v:.6g}" for v in (r["dc_fro"], r["Q"],
                                                                                    *(r[k] for k in keys)))
                for (f, _), (_, r) in zip(CERT_FAMILIES, block, strict=True)]
    spread = max(abs(at(f, lv)["dc_fro"] / lv - 1) for f, _ in CERT_FAMILIES for lv in cert_levels)
    theorem1 = [c for c in certs if c[0].startswith("thm1")]
    measured = [c for c in certs if c[0].startswith("w2")]
    what = []
    if theorem1:
        what.append(" and ".join(c[1] for c in theorem1) + " are the lower bounds on it from Theorem 1's bound through "
                    "Theorem 2 and through Corollary 1, as plug-in estimates with " + CURVATURE_SHORT[curvature])
    if measured:
        what.append(" and ".join(c[1] for c in measured) + (" read" if len(measured) > 1 else " reads")
                    + " the same at the ground-truth budgets (the measured "
                    "W2; the measured translation, the Monte Carlo mean shift, with the residual W2(P, Q - m)), on the "
                    "same paired draws as Q̂")
    note = (f"Clean region A_τ: the {100 * coverage:g}% highest-density sublevel set. At each level the six families "
            f"are matched in ||Δc||_F to within {100 * spread:.1f}%. Q̂(A_τ) is the Monte Carlo share of perturbed "
            f"executed chunks in A_τ (2048 draws); " + "; ".join(what) + ". 0.0% means nothing is certified.")
    md += ["", note]
    stem = stem or f"context_mass_certificates_{coverage:g}{suffix}"
    (out / f"{stem}.md").write_text("\n".join(md) + "\n")
    (out / f"{stem}.tex").write_text("\n".join(tex + ["% " + note]) + "\n")
    (out / f"{stem}.csv").write_text("\n".join(csv) + "\n")
    return md


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--fig", type=Path, required=True)
    ap.add_argument("--table", type=Path, required=True)
    ap.add_argument("--coverage", type=float, default=0.95)
    ap.add_argument("--at", type=float, nargs="*", default=None,
                    help="points-table levels (default: AT, moved to the frame's own matched grid)")
    ap.add_argument("--overlap-family", default=OVERLAP_FAMILY)
    ap.add_argument("--overlap-k", type=int, nargs="*", default=OVERLAP_K)
    ap.add_argument("--curvature", choices=("predicted", "realized", "tube"), default="tube")
    ap.add_argument("--predicted-run", default=PREDICTED_RUN)
    ap.add_argument("--tube-run", default=TUBE_RUN)
    args = ap.parse_args()
    fig, table = args.fig / CURVATURE_DIRS[args.curvature], args.table / CURVATURE_DIRS[args.curvature]
    calib, clean, clean_paired, clouds, measured, bounds, delta = load(args.results)
    if args.curvature != "realized":
        run = args.tube_run if args.curvature == "tube" else args.predicted_run
        bounds = {r["id"]: r for r in use_predicted_curvature(list(bounds.values()), args.results, run)}
        # Theorem 1's T3 and B, and so both certificates and Corollary 1's b, must come from a run that never passes a
        # perturbed state through the flow; the translation m and its spread come from Theorem 1's linear term
        # (run_context_translation: the clean flow and the known Delta c). No true delta_k enters.
        stale = [cid for cid, r in bounds.items() if r.get("curvature_source") != run]
        if stale:
            raise SystemExit(f"{len(stale)} bound rows do not come from {run}: {stale[:3]}")
    reg = regions_from(calib, clean, coverages=COVERAGES)
    rows = mass_rows(reg, clean, clouds, measured, bounds, delta)
    q = args.coverage
    region = {"coverage": q, "c": reg[q]["c"], "P_A": reg[q]["P_A"], "rows": rows[q]}
    n = min(r["n"] for r in rows[q])
    for d in (fig, table):
        d.mkdir(parents=True, exist_ok=True)
    (table / "context_mass.json").write_text(json.dumps(
        {"n_clean": len(clean), "n_min": n, "n_fit": reg["n_fit"], "n_level": reg["n_level"], "alpha": MASS_ALPHA,
         "components": REGION_PCS,
         "regions": {f"{c:g}": {"coverage": c, "c": reg[c]["c"], "P_A": reg[c]["P_A"],
                                "sqrt_E_d2": float(np.sqrt(np.mean(np.square(reg[c]["d"])))), "rows": rows[c]}
                     for c in COVERAGES}}, indent=1))
    # On the empirical measures Theorem 2 at their own W2 can never exceed Q-hat: a check on the margins.
    over = [r["id"] for c in COVERAGES for r in rows[c] if r["w2_thm2"] > r["Q"] + 1e-12]
    if over:
        print(f"WARNING: Measured W2 + Theorem 2 exceeds Q-hat at {over}")
    # insurance on m's sign and coordinate order, which the T1 gate cannot see: m against the measured mean shift
    cos = [float(np.dot(m, d) / (np.linalg.norm(m) * np.linalg.norm(d) + 1e-300)) for cid, m in (
        (cid, delta[cid].mean(0)) for cid in delta) for d in [(clouds[cid][: len(delta[cid])]
                                                            - clean[: len(delta[cid])]).mean(0)]]
    if cos:
        print(f"cos(m, measured mean shift): min {min(cos):.3f}, median {np.median(cos):.3f}")
    for key in ("thm1_thm2", "thm1_cor1"):         # a priori certificates: above Q-hat would be a failed bound
        above = [r["id"] for r in rows[q] if r[key] is not None and r[key] > r["Q"]]
        print(f"{key} above Q-hat at {len(above)} of {sum(r[key] is not None for r in rows[q])} points {above[:8]}")
    # m = 0 is a valid choice too (it gives b = B), so Corollary 1 below Theorem 1 + Theorem 2 would be worth a look
    below = [r["id"] for r in rows[q] if None not in (r["thm1_cor1"], r["thm1_thm2"]) and r["thm1_cor1"] < r["thm1_thm2"]]
    print(f"thm1_cor1 below thm1_thm2 at {len(below)} points {below[:8]}")
    partial = any(r["n"] > n for r in rows[q])
    shown = fr"$\geq${n}" if partial else str(n)
    context_mass.plot(rows[q], region, shown, fig, f"context_mass_{q:g}")
    context_mass.plot(rows[q], region, shown, fig, f"context_mass_{q:g}_corollary1", corollary=True)

    if q == OVERLAP_COVERAGE:
        write_family_overlaps(args.results, calib, clean, clean_paired, clouds, measured, bounds, delta, fig)
    targets = frame_targets(args.results)                 # spatial_t0_step20's levels on this frame's grid
    at, cert_levels = args.at or snap(AT, targets), snap(CERT_LEVELS, targets)
    print("\n".join(write_points(rows[q], at, table, q, "", args.curvature)))
    print("\n".join(write_certificates(rows[q], table, q, "", args.curvature, cert_levels=cert_levels)))
    if args.curvature == "tube":                          # the ground-truth budgets do not depend on the curvature
        print("\n".join(write_certificates(rows[q], args.table, q, certs=CERT_MEASURED,
                                            stem=f"context_mass_certificates_{q:g}_measured_budget",
                                            cert_levels=cert_levels)))
        context_mass.plot(rows[q], region, shown, args.fig, f"context_mass_{q:g}_measured_budget", measured=True)
        over = [r["id"] for r in rows[q] if r["w2_cor1"] > r["Q"] + 1e-12]
        print(f"Measured W2 + Corollary 1 above Q-hat at {len(over)} points {over[:8]}")
    print(f"P-hat(A_τ) {reg[q]['P_A']:.4f} on {len(clean)} clean draws; sqrt(E d^2) "
          f"{np.sqrt(np.mean(np.square(reg[q]['d']))):.4f}; Q-hat on >= {n} draws; "
          f"Theorem 1 at {sum(r['thm1_thm2'] is not None for r in rows[q])}, Corollary 1 at "
          f"{sum(r['thm1_cor1'] is not None for r in rows[q])} of {len(rows[q])} points")


if __name__ == "__main__":
    main()
