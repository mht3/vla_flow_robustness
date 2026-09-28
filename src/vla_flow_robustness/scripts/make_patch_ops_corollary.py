"""Theorem 1 + Corollary 1 against the Monte Carlo Q-hat(A_tau) for the perturbations of make_patch_ops_table: the
table in its layout, and two figures of one perturbation (CPU, about a minute per task).

    python -m vla_flow_robustness.scripts.make_patch_ops_corollary --out tables/pi05_libero_finetuned \
        --fig figures/pi05_libero_finetuned/spatial_t0_step20

Per task of make_patch_ops_table.TASKS, every cell with run_example_mass' clouds and first-order displacements
(<run>/mass/<id>.npz) and run_example_bound's row: the region A_tau, tau = TAU, is write_family_overlaps' (a kernel
density on the leading OVERLAP_PCS components of the task's pooled clean sample, run_context_shift's 512 seed-0 and
run_context_mass's 1536 seed-4 chunks), and Q-hat(A_tau) and Theorem 1 + Corollary 1 are make_context_mass.mass_rows'
(Corollary 1 is the paper's only corollary, the probability bound after translation: m = E[delta], b = the residual RMS
about m scaled by (n + 1) / (n - 1), plus T3). Writes <out>/patch_ops_corollary2.{tex,md,csv}: Q-hat to a whole
percent, the certificate floored to a whole percent (a lower bound rounded up would claim more than it certifies),
"--" where a cell is not computed.

For --figure-task and --figure-op (default Spatial Task 0's global brightness) it also writes to --fig
context_region_overlap_<op>_<levels>.pdf, a panel per level on PC1-PC2 (as make_object_patch_overlap), and
context_region_pairs_<op>_dc<level>.pdf at --pairs-level: the clean and the perturbed camera image, then the clouds
on PC1-PC2, PC1-PC3 and PC2-PC3 over A_tau's shadow on each. And context_region_shift_<ops>_dc<level>.pdf: a row
per --shift-ops operator at --shift-level (one level, or one per operator: then the name gives each operator's
level), the image difference o' - o and the clouds on the same three planes, the
row labelled with ||Delta c||_F, Q-hat and the certificate.
"""

import argparse
from pathlib import Path

import numpy as np

from ..plotting import region_overlap
from ..robustness_bound.region import kde_nd_shadow
from ..robustness_bound.transport import executed
from .collect_figure_data import regions_from
from .make_context_mass import COVERAGES, OVERLAP_PCS, jsonl, mass_rows
from .make_patch_ops_table import LEVELS, RESULTS, ROWS, TASKS, tex

TAU = 0.95
LABEL = "Theorem 1 + Corollary 1"
PAIRS = ((0, 1), (0, 2), (1, 2))
OP_TITLE = {"global_brightness": "brightness", "global_contrast": "contrast", "noise": "patch noise (bowl)",
            "blur": "patch blur", "saturation": "patch saturation", "warp": "patch warp"}


def pct(v, floor=False):
    return "--" if v is None else f"{np.floor(100 * max(v, 0.0)) if floor else round(100 * v):.0f}\\%"


def cells(row):
    """(Q-hat, Theorem 1 + Corollary 1) as table text."""
    return ("--", "--") if row is None else (pct(row["Q"]), pct(row["thm1_cor1"], floor=True))


def task_rows(root, frame, sources):
    """({(op, level): mass_rows row}, the region, the seed-0 clean chunks, {cid: (perturbed chunks, delta, folder)})
    for one task, or None where its clean samples are not there."""
    shift, mass = root / frame / "context_shift", root / frame / "context_mass"
    paths = (root / frame / "calibration" / "clean.npz", shift / "clouds" / "clean.npz", mass / "clouds" / "clean.npz")
    if not all(p.exists() for p in paths):
        return None
    measured, bounds, clouds, delta, where, level_of = {}, {}, {}, {}, {}, {}
    for op, folder in sources.items():
        for r in jsonl(root / frame / folder / "bound" / "conditions.jsonl"):
            family = r.get("family", folder)
            level = round(r["target_dc"])
            saved = root / frame / folder / "mass" / f"{r['id']}.npz"
            if level not in LEVELS or not (family == op or (op == "noise" and family == folder)) or not saved.exists():
                continue
            s = np.load(saved)
            cid = r["id"]
            measured[cid] = {"id": cid, "family": op, "k": r.get("k"), "dc_fro": r["dc_fro"], "du_norm": r["du_norm"],
                             "w2": r["w2"]}
            bounds[cid] = {"B_known": r["B"], "T3_known": r["T3"], "diverged_known": r["diverged"]}
            clouds[cid], delta[cid], where[cid] = s["a"].astype(np.float64), s["delta"].astype(np.float64), folder
            level_of[cid] = level
    calib = executed(np.load(paths[0])["z"])
    clean_paired = np.load(paths[1])["a"].astype(np.float64)
    clean = np.vstack([clean_paired, np.load(paths[2])["a"]])
    reg = regions_from(calib, clean, k=OVERLAP_PCS, density="kde_nd", coverages=COVERAGES)
    rows = mass_rows(reg, clean, clouds, measured, bounds, delta)[TAU] if clouds else []
    out = {(measured[r["id"]]["family"], level_of[r["id"]]): {**r, "source": where[r["id"]]} for r in rows}
    return out, reg, clean_paired, len(clean), {cid: (clouds[cid], delta[cid], where[cid]) for cid in clouds}


def project(reg, a):
    return (np.asarray(a, dtype=np.float64) - reg["mu"]) @ reg["components"].T


def shadow_of(reg, planes, pair):
    """A_tau's shadow on the plane of `pair`, on a grid spanning the drawn points with room on every side."""
    pts = np.vstack([p[:, list(pair)] for p in planes])
    lo, hi = pts.min(0), pts.max(0)
    axes = [np.linspace(lo[k] - 0.6 * (hi[k] - lo[k]), hi[k] + 0.6 * (hi[k] - lo[k]), 140) for k in (0, 1)]
    return (*axes, kde_nd_shadow(reg["density"], *axes, pair=pair), reg[TAU]["c"])


def title_of(_, r):
    cert = r["thm1_cor1"]
    return [fr"$\|\Delta c\|_F = {r['dc_fro']:.3g}$", fr"$\hat Q(A_\tau) = {100 * r['Q']:.1f}\%$",
            f"{LABEL}: not computed" if cert is None else f"{LABEL}: vacuous" if cert <= 0
            else fr"{LABEL} $\geq {np.floor(100 * cert):.0f}\%$"]


def figures(root, fig, frame, op, pairs_level, task):
    """The overlap figure over LEVELS and the pairs figure at `pairs_level` for one operator of one task."""
    rows, reg, clean_paired, n_total, data = task
    cids = {lv: rows[(op, lv)]["id"] for lv in LEVELS if (op, lv) in rows}
    if not cids:
        print(f"{frame} {op}: no computed cells, no figures")
        return
    pc_clean = project(reg, clean_paired)
    pcs = {cid: project(reg, data[cid][0][: len(clean_paired)]) for cid in cids.values()}
    by_id = {r["id"]: r for r in rows.values()}
    fig.mkdir(parents=True, exist_ok=True)
    name = f"context_region_overlap_{op}_" + "_".join(f"{by_id[c]['dc_fro']:.0f}" for c in cids.values())
    region_overlap.plot_families(pc_clean, pcs, {c: by_id[c] for c in cids.values()},
                                 shadow_of(reg, [pc_clean, *pcs.values()], (0, 1)), fig, name,
                                 families=list(cids.values()), n_total=n_total, pcs=OVERLAP_PCS,
                                 layout=(1, len(cids)), title_of=title_of)
    print(f"wrote {fig / name}.pdf")
    if pairs_level not in cids:
        return
    cid = cids[pairs_level]
    shown = np.load(root / frame / data[cid][2] / "examples.npz")
    key = cid if cid in shown.files else next(k for k in shown.files if k.startswith(f"{cid}__"))
    clean_key = "clean" if "clean" in shown.files else next(k for k in shown.files if k.startswith("clean"))
    shadows = {pair: shadow_of(reg, [pc_clean, pcs[cid]], pair) for pair in PAIRS}
    name = f"context_region_pairs_{op}_dc{pairs_level:g}"
    region_overlap.plot_pairs((shown[clean_key], shown[key]), pc_clean, pcs[cid], shadows, fig, name,
                              ("clean", f"{OP_TITLE.get(op, op)}\n" fr"$\|\Delta c\|_F = {by_id[cid]['dc_fro']:.0f}$"),
                              n_total=n_total,
                              pcs=OVERLAP_PCS)
    print(f"wrote {fig / name}.pdf")


def shift_figure(root, fig, frame, ops, levels, task):
    """context_region_shift_<ops>_dc<level>.pdf: a row per operator of one task, at one level for all or `levels`
    one per operator (context_region_shift_<op>_dc<level>_<op>_dc<level>...pdf)."""
    rows, reg, clean_paired, _, data = task
    levels = list(levels) * len(ops) if len(levels) == 1 else list(levels)
    if len(levels) != len(ops) or any((op, lv) not in rows for op, lv in zip(ops, levels, strict=True)):
        print(f"{frame}: not every one of {ops} is computed at {levels}, no shift figure")
        return
    pc_clean = project(reg, clean_paired)
    spec = []
    for op, level in zip(ops, levels, strict=True):
        r = rows[(op, level)]
        shown = np.load(root / frame / data[r["id"]][2] / "examples.npz")
        key = r["id"] if r["id"] in shown.files else next(k for k in shown.files if k.startswith(f"{r['id']}__"))
        clean_key = "clean" if "clean" in shown.files else next(k for k in shown.files if k.startswith("clean"))
        cert = r["thm1_cor1"]
        verdict = "vacuous" if cert is None or cert <= 0 else fr"$\geq {np.floor(100 * cert):.0f}\%$"
        spec.append({"label": f"{OP_TITLE.get(op, op)}\n" fr"$\|\Delta c\|_F = {r['dc_fro']:.0f}$",
                     "summary": fr"$\hat Q(A_\tau) = {100 * r['Q']:.1f}\%$,  {LABEL}: {verdict}",
                     "diff": (shown[key].astype(np.float64) - shown[clean_key].astype(np.float64)) / 255,
                     "clean": pc_clean, "cloud": project(reg, data[r["id"]][0][: len(clean_paired)])})
    shadows = {pair: shadow_of(reg, [pc_clean, *(s["cloud"] for s in spec)], pair) for pair in PAIRS}
    fig.mkdir(parents=True, exist_ok=True)
    name = (f"context_region_shift_{'_'.join(ops)}_dc{levels[0]:g}" if len(set(levels)) == 1
            else "context_region_shift_" + "_".join(f"{op}_dc{lv:g}" for op, lv in zip(ops, levels, strict=True)))
    region_overlap.plot_shift_rows(spec, shadows, fig, name)
    print(f"wrote {fig / name}.pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fig", type=Path, required=True)
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--figure-task", default="spatial_t0_step20")
    ap.add_argument("--figure-op", default="global_brightness")
    ap.add_argument("--pairs-level", type=int, default=500)
    ap.add_argument("--shift-ops", nargs="+", default=("global_brightness", "noise"))
    ap.add_argument("--shift-level", type=int, nargs="+", default=(250,), help="one, or one per --shift-ops")
    args = ap.parse_args()
    table, csv = {}, ["task,operator,target_dc,source,dc_fro,Q,Q_cp,thm1_cor1,m_norm,b,thm1_thm2,w2_cor1"]
    for frame, _, sources in TASKS:
        task = task_rows(args.results, frame, sources)
        if task is None:
            print(f"{frame}: no clean Monte Carlo samples yet, its cells stay --")
            continue
        rows, reg = task[0], task[1]
        print(f"{frame}: region {OVERLAP_PCS} PCs, level {reg[TAU]['c']:.4g}, clean P-hat(A) {reg[TAU]['P_A']:.4f}; "
              f"{len(rows)} cells")
        for (op, lv), r in sorted(rows.items()):
            table[(frame, op, lv)] = r
            csv.append(",".join(str(v) for v in (frame, op, lv, r["source"], r["dc_fro"], r["Q"], r["Q_cp"],
                                                  r["thm1_cor1"], r["m_norm"], r["b"], r["thm1_thm2"], r["w2_cor1"])))
            if r["thm1_cor1"] is not None and r["thm1_cor1"] > r["Q"] + 1e-12:
                print(f"WARNING {frame} {op} {lv}: {LABEL} {r['thm1_cor1']:.4f} above Q-hat {r['Q']:.4f}")
        if frame == args.figure_task:
            figures(args.results, args.fig, frame, args.figure_op, args.pairs_level, task)
            shift_figure(args.results, args.fig, frame, list(args.shift_ops), args.shift_level, task)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "patch_ops_corollary2.tex").write_text(
        tex(table, cell=cells, metrics=(r"$\hat Q(A_\tau)$", r"\textbf{Thm.~1 + Corollary~1}")))
    heads = [f"{t.split('LIBERO ')[-1]} · {lv}" for _, t, _ in TASKS for lv in LEVELS]
    md = ["| perturbation | " + " | ".join(heads) + " |",
          "|---" + "|---:" * (len(TASKS) * len(LEVELS)) + "|"]
    for op, name in ROWS:
        md.append(f"| {name} | " + " | ".join(" / ".join(cells(table.get((f, op, lv)))) for f, _, _ in TASKS
                                              for lv in LEVELS).replace("\\%", "%") + " |")
    (args.out / "patch_ops_corollary2.md").write_text(f"Q-hat(A_tau) / {LABEL}, tau = {TAU}\n\n" + "\n".join(md) + "\n")
    (args.out / "patch_ops_corollary2.csv").write_text("\n".join(csv) + "\n")
    print("\n".join(md))
    print(f"wrote {args.out}/patch_ops_corollary2.{{tex,md,csv}}")


if __name__ == "__main__":
    main()
