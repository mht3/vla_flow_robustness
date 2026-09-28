"""run_context_shift's results -> the context-magnitude figure and its matched table (CPU, seconds).

    python -m vla_flow_robustness.scripts.make_context_shift \
        --results results/pi05_libero_finetuned/spatial_t0_step20/context_shift \
        --fig figures/pi05_libero_finetuned/spatial_t0_step20 --table tables/pi05_libero_finetuned/spatial_t0_step20

The main table has one row per family, largest gain first: the plateau gain W2 / ||Delta c||_F, the image change
and the context operator norm per unit ||Delta c||_F (both constant over the plateau), and W2 at each matched
||Delta c||_F level nearest to --levels. A last row gives max / min across families per column. W2 equals the paired
RMS in every condition, so one number stands for both. The full per-condition data go to context_shift_all.csv.

Writes context_shift{,_loglog,_linear,_linear_w2}.pdf to --fig, and context_shift_matched.{md,tex},
context_shift_points.{md,tex,csv} (every family at --points, the plotted quantities as they are), context_shift_all.csv
and context_shift_caption.txt to --table.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ..plotting import context_shift
from ..plotting.context_shift import GAIN_UNIT, LABEL, order, plateau_gain

SHIFT_UNIT = 1e-3


def label(f):
    """A table label: the image family's, or that of a synthetic context direction of run_context_directions."""
    if f.startswith("random_s"):
        return f"random direction {int(f[len('random_s'):]) + 1}"
    return "worst direction" if f == "worst" else LABEL[f]


WORST_LINEAR = (0.1, 1.0)   # the worst direction is linear only here: its shift saturates beyond ||Delta c||_F ~ 1


def linear_gain(rows, family):
    """The plateau gain, except for the worst direction, whose gain is taken over WORST_LINEAR (it has no plateau:
    its W2 / ||Delta c||_F falls from 0.58 at ||Delta c||_F <= 1 as the shift saturates)."""
    if family != "worst":
        return plateau_gain(rows, family)
    lo, hi = WORST_LINEAR
    return float(np.median([r["w2"] / r["dc_fro"] for r in rows if r["family"] == family and lo <= r["dc_fro"] <= hi]))


def synthetic_names(syn):
    return sorted({r["family"] for r in syn if r["family"].startswith("random")}) + \
        (["worst"] if any(r["family"] == "worst" for r in syn) else [])


def sig3(v):
    """Three significant figures in plain decimals, trailing zeros kept: 0.000530, 89.0, 992, 1010."""
    if v == 0:
        return "0"
    d = 2 - int(np.floor(np.log10(abs(v))))
    return f"{round(v, d):.{max(d, 0)}f}"


# The 20 of run_context_shift's 30 matched ||Delta c||_F levels every context figure and table draws (the user's
# choice, 2026-09-25: the same points in every plot, and 20 rather than 30 for the tube's cost): every level a table
# or figure reads (k = 7, 14, 17, 20, 22, 23, 25, 27) and a spread elsewhere, denser at the top. The runs keep all 30.
PLOT_LEVELS = frozenset((0, 2, 4, 6, 7, 9, 11, 13, 14, 16, 17, 19, 20, 21, 22, 23, 24, 25, 27, 29))


def plotted(rows):
    """The rows on PLOT_LEVELS (a row has run_context_shift's grid index k)."""
    return [r for r in rows if r.get("k") in PLOT_LEVELS]


def load(results):
    rows = [json.loads(line) for line in (results / "conditions.jsonl").read_text().splitlines()]
    floors = {r["family"]: r["paired_rms"] for r in rows if r.get("control")}
    targets = json.loads((results / "targets.json").read_text())["targets"]
    return plotted(r for r in rows if not r.get("control")), floors, np.asarray(targets)


def levels_of(targets, levels):
    """The PLOT_LEVELS indices whose targets are nearest (in log) to each of `levels`."""
    ks = np.array(sorted(k for k in PLOT_LEVELS if k < len(targets)))
    t = np.log(np.asarray(targets)[ks])
    return sorted({int(ks[np.argmin(np.abs(t - np.log(v)))]) for v in levels})


def per_unit(rows, family, key):
    """The family's `key` per unit ||Delta c||_F, the median over the PLATEAU range: constant there, so one column
    stands for every level. None for a key the family does not have (||Delta o|| of a synthetic direction)."""
    lo, hi = context_shift.PLATEAU
    vals = [r[key] / r["dc_fro"] for r in rows if r["family"] == family and lo <= r["dc_fro"] <= hi
            and r.get(key) is not None]
    return float(np.median(vals)) if vals else None


def pivot(rows, ks, names=None):
    """[(family, plateau gain, ||Delta o|| / ||Delta c||_F, ||Delta c||_op / ||Delta c||_F, [W2 per level])], largest
    gain first (or in the order of `names`), and the max / min of every column."""
    names = order(rows) if names is None else names
    table = [(f, linear_gain(rows, f), per_unit(rows, f, "du_norm"), per_unit(rows, f, "dc_op"),
              [next(r for r in rows if r["family"] == f and r["k"] == k)["w2"] for k in ks]) for f in names]
    cols = [[t[1] for t in table], [t[2] for t in table], [t[3] for t in table]]
    cols += [[t[4][i] for t in table] for i in range(len(ks))]
    return table, [max(c) / min(c) if None not in c else None for c in cols]


def write_tables(rows, floors, targets, ks, out, draws, syn=()):
    table, spread = pivot(rows, ks)
    extra = pivot(list(syn), ks, synthetic_names(syn))[0] if syn else []
    lv = [f"{targets[k]:.3g}" for k in ks]
    head = ["family", "plateau W2 / ‖Δc‖_F (×10⁻⁴)", "‖Δo‖ / ‖Δc‖_F", "‖Δc‖_op / ‖Δc‖_F"] + \
        [f"W2 @ ‖Δc‖_F≈{v} (×10⁻³)" for v in lv]
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    def cells(f, g, du, op, ws):
        return [label(f), sig3(g / GAIN_UNIT) + ("†" if f == "worst" else ""), "--" if du is None else sig3(du),
                sig3(op)] + [sig3(w / SHIFT_UNIT) for w in ws]

    for t in table:
        vals = cells(*t)
        md.append("| " + " | ".join(vals) + " |")
    sp = [f"{v:.3g}×" for v in spread]
    md.append("| **max / min** | " + " | ".join(f"**{v}**" for v in sp) + " |")
    if extra:                           # the synthetic context directions, no image behind them
        md.append("| *synthetic context directions* |" + " |" * (len(head) - 1))
        for t in extra:
            vals = cells(*t)
            md.append("| " + " | ".join(vals) + " |")
    (out / "context_shift_matched.md").write_text("\n".join(md) + "\n")

    keys = ("family", "k", "target_dc", "du_norm", "clipped", "dc_fro", "dc_fro_rel", "dc_op", "w2", "paired_rms",
            "repaired", "mean_shift")
    (out / "context_shift_all.csv").write_text(
        "\n".join([",".join(keys)] + [",".join(str(r.get(key)) for key in keys)
                                      for r in sorted(rows, key=lambda r: (r["family"], r["k"]))]) + "\n")

    kept = sum(r["repaired"] == 0 for r in rows)
    ratio = [r["dc_vs_target"] for r in rows]
    tabled = [r for r in rows if r["k"] in ks]
    floor_margin = min(r["paired_rms"] / floors[r["family"]] for r in tabled)
    mean_share = min(r["mean_shift"] / r["w2"] for r in rows)
    clip = {f: min((r["dc_fro"] for r in rows if r["family"] == f and r.get("clipped")), default=None)
            for f in order(rows)}
    clipped = ", ".join(f"{LABEL[f]} from {v:.3g}" for f, v in sorted(clip.items(), key=lambda kv: kv[1] or 1e9)
                        if v is not None)
    most = max(r["repaired"] for r in rows)
    caption = [f"W2 by optimal assignment equals the shared-noise paired RMS in {kept} of {len(rows)} conditions "
               + ("(no draw re-paired); " if most == 0 else f"(at most {round(most * draws)} of {draws} draws re-paired); ")
               + "||mean shift|| is at least "
               f"{100 * np.floor(100 * mean_share) / 100:.0f}% of W2.",
               "||Δo|| is the l2 norm of the change of both camera inputs (preprocessed pixels in [-1, 1]); actions are "
               "in the policy's normalized units (each dimension standardized by its training mean and std).",
               f"Measured ||Δc||_F is within {min(ratio):.3f}-{max(ratio):.3f} of its matched target.",
               f"Plateau: median over {context_shift.PLATEAU[0]:g} <= ||Δc||_F <= {context_shift.PLATEAU[1]:g}, where "
               "each family's shift is proportional to ||Δc||_F; the per-unit columns are the same at every level.",
               f"Every tabled W2 is more than {10 * int(floor_margin // 10)} float32 floors of its family.",
               f"Figure only: above ||Δc||_F ~ 100 the response turns nonlinear; the clip to [-1, 1] shortens ||Δo|| "
               f"for {clipped}. At the smallest sizes the shift is 5-16x its float32 floor (the wiggles there)."]
    if extra:
        gains = {t[0]: t[1] for t in extra}
        rand = [v for k, v in gains.items() if k.startswith("random")]
        fam = [t[1] for t in table]
        w_at = {round(r["dc_fro"], 2): r["w2"] for r in syn if r["family"] == "worst"}
        k1 = min(w_at, key=lambda v: abs(np.log(v)))            # the worst direction's size nearest ||Delta c||_F = 1
        caption.append(f"Synthetic context directions (c' = c + t u, ||u||_F = 1 on the valid tokens, no image): "
                       f"random (isotropic Gaussian) directions have plateau gains {min(rand) / GAIN_UNIT:.2f}-"
                       f"{max(rand) / GAIN_UNIT:.2f} x1e-4, against the image families' {min(fam) / GAIN_UNIT:.2f}-"
                       f"{max(fam) / GAIN_UNIT:.2f}. † The worst direction (top eigenvector of E[A^T A], A the "
                       f"linearized context -> executed-action map) has gain {gains['worst'] / GAIN_UNIT:.0f} x1e-4 "
                       f"over {WORST_LINEAR[0]:g} <= ||Δc||_F <= {WORST_LINEAR[1]:g}, "
                       f"{gains['worst'] / max(fam):.0f}-{gains['worst'] / min(fam):.0f}x the image families; beyond "
                       f"that its shift saturates (W2 = {w_at[k1]:.2f} at ||Δc||_F = {k1:g}, already above the "
                       "clean-vs-clean unpaired W2).")
    (out / "context_shift_caption.txt").write_text("\n".join(caption) + "\n")
    return md, caption


TEX_NAME = {"worst": "Optimized context"}      # the appendix table's names (label() otherwise, sentence case)


def tex_name(f):
    if f.startswith("random_s"):
        return f"Random context {int(f[len('random_s'):]) + 1}"
    return TEX_NAME.get(f) or label(f)[:1].upper() + label(f)[1:]


def write_matched_tex(rows, targets, ks, out, syn=()):
    """context_shift_matched.tex, the appendix table: one block per matched ||Delta c||_F of `ks`, the image families
    (largest gain first) and then the synthetic context directions, with the measured ||Delta c||_F, ||Delta o||_2
    (* where the clip to [-1, 1] shortened it), ||Delta c||_op and the empirical W2, which equals the paired RMS to
    three figures in every condition here (both are printed, "W2 / RMS", where they differ)."""
    image, synthetic = order(rows), synthetic_names(syn)
    rows = list(rows) + list(syn)

    def cells(f, k):
        r = next(r for r in rows if r["family"] == f and r["k"] == k)
        du = "--" if r.get("du_norm") is None else sig3(r["du_norm"])
        w2, rms = sig3(r["w2"]), sig3(r["paired_rms"])
        return [tex_name(f), sig3(r["dc_fro"]), f"${du}^{{*}}$" if r.get("clipped") else du, sig3(r["dc_op"]),
                w2 if w2 == rms else f"{w2} / {rms}"]

    name_w = max(len(tex_name(f)) for f in image + synthetic) + 1
    tex = [r"\begin{tabular}{@{}lrrrr@{}}", r"    \toprule", "    Perturbation", r"    & $\|\Delta c\|_F$",
           r"    & $\|\Delta o\|_2$", r"    & $\|\Delta c\|_{\mathrm{op}}$",
           r"    & \shortstack{Empirical $W_2$\\ / paired RMS} \\", r"    \midrule", ""]
    for i, k in enumerate(ks):
        block = [cells(f, k) for f in image + synthetic]
        width = [max(len(c[j]) for c in block) for j in range(5)]

        def line(c, width=width):
            return ("    " + c[0].ljust(name_w) + " & " + c[1].rjust(width[1]) + " & "
                    + " & ".join(c[j].ljust(width[j]) for j in (2, 3, 4)) + r" \\")
        tex += [rf"    \multicolumn{{5}}{{@{{}}l}}{{\textbf{{Matched context magnitude $\approx {sig3(targets[k])}$}}}} \\",
                r"    \addlinespace[3pt]"]
        tex += [line(c) for c in block[:len(image)]]
        if synthetic:
            tex += [r"    \addlinespace[4pt]"] + [line(c) for c in block[len(image):]]
        tex += [r"    \bottomrule", r"\end{tabular}"] if i == len(ks) - 1 else [r"    \midrule", ""]
    (out / "context_shift_matched.tex").write_text("\n".join(tex) + "\n")


def write_points(rows, targets, ks, out, syn=()):
    """Every family at a few matched ||Delta c||_F points, the plotted quantities as they are: one block per point,
    columns ||Delta c||_F, ||Delta o||, ||Delta c||_op, paired RMS, W2 (context_shift_points.{md,tex,csv})."""
    fams = order(rows) + synthetic_names(syn)
    rows = list(rows) + list(syn)
    md = ["| family | ‖Δc‖_F | ‖Δo‖ | ‖Δc‖_op | paired RMS | W2 |", "|" + "---|" * 6]
    tex = [r"\begin{tabular}{l rrrrr}", r"\toprule",
           r"family & $\|\Delta c\|_F$ & $\|\Delta o\|_2$ & $\|\Delta c\|_{\mathrm{op}}$ & paired RMS & $W_2$ \\"]
    csv = ["target_dc,family,dc_fro,du_norm,dc_op,paired_rms,w2,clipped"]
    clipped = False
    for k in ks:
        tex += [r"\midrule", rf"\multicolumn{{6}}{{l}}{{\emph{{matched $\|\Delta c\|_F \approx {targets[k]:.3g}$}}}} \\"]
        md.append(f"| *‖Δc‖_F ≈ {targets[k]:.3g}* | | | | | |")
        for f in fams:
            r = next(r for r in rows if r["family"] == f and r["k"] == k)
            clipped |= bool(r.get("clipped"))
            du = "--" if r.get("du_norm") is None else sig3(r["du_norm"]) + ("*" if r.get("clipped") else "")
            vals = [label(f), sig3(r['dc_fro']), du,
                    sig3(r['dc_op']), sig3(r['paired_rms']), sig3(r['w2'])]
            md.append("| " + " | ".join(vals) + " |")
            tex.append(" & ".join(vals) + r" \\")
            csv.append(",".join(str(v) for v in (targets[k], f, r["dc_fro"], r["du_norm"], r["dc_op"],
                                                 r["paired_rms"], r["w2"], bool(r.get("clipped")))))
    tex += [r"\bottomrule", r"\end{tabular}"]
    if clipped:
        note = "* ||Δo|| shortened by more than 5% by the clip of the pixels to [-1, 1]."
        md += ["", note]
        tex.append("% " + note)
    (out / "context_shift_points.md").write_text("\n".join(md) + "\n")
    (out / "context_shift_points.tex").write_text("\n".join(tex) + "\n")
    (out / "context_shift_points.csv").write_text("\n".join(csv) + "\n")
    return md


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--fig", type=Path, required=True)
    ap.add_argument("--table", type=Path, required=True)
    ap.add_argument("--levels", type=float, nargs="*", default=(1.0, 10.0, 100.0))
    ap.add_argument("--points", type=float, nargs="*", default=(1.0, 10.0, 100.0, 1000.0),
                    help="the matched ||Delta c||_F points of the plain data table (context_shift_points)")
    ap.add_argument("--synthetic", type=Path, default=None,
                    help="run_context_directions' folder (default: context_directions beside --results, if present)")
    args = ap.parse_args()
    rows, floors, targets = load(args.results)
    syn_dir = args.synthetic or args.results.parent / "context_directions"
    syn = plotted([json.loads(line) for line in (syn_dir / "conditions.jsonl").read_text().splitlines()]
                  if (syn_dir / "conditions.jsonl").exists() else [])
    draws = json.loads((args.results / "summary.json").read_text())["draws"]
    args.fig.mkdir(parents=True, exist_ok=True)
    args.table.mkdir(parents=True, exist_ok=True)
    for scale in context_shift.SCALES:          # the paper keeps the gain view; the other two are for reference
        context_shift.plot(rows, args.fig, scale=scale, synthetic=syn,
                           name="context_shift" if scale == "gain" else f"context_shift_{scale}")
    md, caption = write_tables(rows, floors, targets, levels_of(targets, args.levels), args.table, draws, syn)
    points = write_points(rows, targets, levels_of(targets, args.points), args.table, syn)
    write_matched_tex(rows, targets, levels_of(targets, args.points), args.table, syn)
    print("\n".join(md + [""] + caption + [""] + points))


if __name__ == "__main__":
    main()
