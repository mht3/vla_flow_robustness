"""Theorem 1 against the measured shift, with the context change on the x axis: the context-space twin of
perturbation_scaling.plot_observation, one panel per image family.

Per panel, at the 30 matched ||Delta c||_F of run_context_shift: the measured W2 (black line) and the shared-noise
paired RMS (black points on it; the two are equal in every condition here), Theorem 1 with the context change known
(dashed, the family colour; the observation figure's bound style), and the unpaired clean-vs-clean W2 (dash-dot). A
diverged envelope is an open triangle at the top of its panel. Theorem 1 with the context change estimated by
J_VLM Delta o (B_est) is recorded by run_context_bound but not drawn here.

The worst-case figure (`worst`) adds Theorem 1 with the curvature worst case over the flow-state direction only
(B_worst_delta, a thin solid line) and over the joint direction of delta_k and Delta c (B_worst, round dots). A
diverged worst-case envelope runs through the top of the panel.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .perturbation_scaling import (
    BASELINE_STYLE,
    BOUND_MARK,
    BOUND_STYLE,
    DIVERGED_STYLE,
    HANDLE,
    KNOWN_STYLE,
    OFF_PAGE,
    sparse,
)
from .style import CLEAN_BASELINE, FAMILY_COLOR, GRID, INK, MAIN_SCALE, MUTED, PANEL_TITLE, TEXTW, save, use_style

# The measured series are translucent and Theorem 1 is drawn over them: where the bound is tight (up to
# ||Delta c||_F ~ 100) its coloured dashes lie on the grey line, so coincidence reads as coincidence.
W2_LINE = dict(color=INK, lw=1.0, alpha=0.45, zorder=8)
W2_POINTS = dict(ls="", marker="o", ms=2.4, color=INK, mec=INK, mew=0.5, alpha=0.45, zorder=9)
THM1_ON_TOP = 10
KNOWN_LABEL = "Theorem 1"
# the tube curvature IS Theorem 1 (the paper's statement); the other estimates are named by their curvature
WORST_LABEL = r"Theorem 1, Worst Direction Curvature ($\delta_k$ and $\Delta c$)"
WORST_DELTA_LABEL = r"Theorem 1, Worst-Case $\delta_k$ Curvature"
TUBE_LABEL = "Theorem 1"
ACTUAL_LABEL = "Theorem 1, Actual Direction Curvature"
ACTUAL_STYLE = dict(lw=1.2, zorder=THM1_ON_TOP + 0.5)          # solid: the realized (a posteriori) direction
# a thin solid line under Theorem 1's dashes (a band would read as an interval); it coincides with them where T1
# dominates B (small ||Delta c||_F), while T3 is already several times larger -- the T3 cost is in make_context_bound's
# context_curvature_blocks
WORST_DELTA_STYLE = dict(lw=1.0, ls=(0, (2, 1.5)))
WORST_TOP = 1e2      # the worst-case bound leaves any readable range: the panels stop here and its line runs off the top


def plot(rows, unpaired, out, name="context_bound", families=MAIN_SCALE, worst=False):
    """`rows`: one dict per condition with family ("ray_<f>"), dc_fro, w2, paired_rms, B_known (None when the
    envelope diverged) and diverged_known. `worst` also draws B_worst, Theorem 1 with the worst-case curvature
    (make_context_bound.worst_case_curvature; round dots), and B_worst_delta, the worst case over delta_k alone
    (make_context_bound.worst_delta_curvature; a thin solid line), on panels that stop at WORST_TOP; a curve larger than that,
    or diverged, runs off the top."""
    use_style(7.5, 0.7)
    fig, axs = plt.subplots(2, 3, figsize=(TEXTW, 4.1), sharey=True, gridspec_kw=dict(wspace=0.12, hspace=0.42))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.95, bottom=0.2)
    measured = [v for r in rows for v in (r["w2"], r["paired_rms"]) if v > 0] + ([unpaired] if unpaired else [])
    lo, hi = min(measured) / 2, (WORST_TOP if worst else max(measured) * 6)
    worst_delta_any = False
    diverged_any = False
    for ax, f in zip(axs.flat, families, strict=True):
        rs = sorted((r for r in rows if r["family"] == f), key=lambda r: r["dc_fro"])
        color = FAMILY_COLOR[f]
        x = np.array([r["dc_fro"] for r in rs])
        if unpaired:
            ax.axhline(unpaired, **BASELINE_STYLE)
        keep = [r.get("B_known") is not None for r in rs]
        xs, ys = x[keep], np.array([r["B_known"] for r, k in zip(rs, keep, strict=True) if k])
        ax.plot(xs, ys, color=color, **{**BOUND_STYLE, "zorder": THM1_ON_TOP})
        dead = x[[bool(r.get("diverged_known")) for r in rs]]
        if len(dead):
            diverged_any = True
            ax.plot(dead, np.full(len(dead), hi / 1.6), color=color, mec=color, **DIVERGED_STYLE)
        if worst:
            def curve(key, diverged, rs=rs):
                return np.array([OFF_PAGE if r.get(diverged) else np.nan if r.get(key) is None else r[key] for r in rs])
            wy = curve("B_worst", "diverged_worst")
            ax.plot(x, wy, color=color, **{**KNOWN_STYLE, "zorder": THM1_ON_TOP - 0.5})
            dy = curve("B_worst_delta", "diverged_worst_delta")
            if np.isfinite(dy).any():
                worst_delta_any = True
                mark = dict(marker="o", **BOUND_MARK) if sparse(x[np.isfinite(dy)], x) else {}    # a partial run
                ax.plot(x, dy, color=color, **{**WORST_DELTA_STYLE, "zorder": THM1_ON_TOP - 1}, **mark)
        if worst:
            ay = np.array([OFF_PAGE if r.get("diverged_realized") else np.nan if r.get("B_realized") is None
                           else r["B_realized"] for r in rs])
            ax.plot(x, ay, color=color, **ACTUAL_STYLE)
        ax.plot(x, [r["w2"] for r in rs], **W2_LINE)
        if not worst:                                     # the worst-case figure drops the paired RMS points
            ax.plot(x, [r["paired_rms"] for r in rs], mfc=INK, **W2_POINTS)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(lo, hi)
        ax.set_xlabel(r"$\|\Delta c\|_F$", fontsize=6.8, labelpad=1.5)
        ax.set_title(PANEL_TITLE[f], fontsize=6.6, pad=2.5, color=INK)
        ax.grid(alpha=0.6, color=GRID, lw=0.5)
        ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.3)
    for row in axs:
        row[0].set_ylabel("action units", fontsize=7)
    # ncol=2 fills column by column: measured W2, unpaired W2(P, P), [paired RMS, Theorem 1], then the worst cases,
    # directional -> delta_k only -> delta_k and Delta c
    handles = [Line2D([], [], **W2_LINE)]
    labels = [r"measured $W_2(P,Q)$"]
    if unpaired:
        handles.append(Line2D([], [], **BASELINE_STYLE))
        labels.append(CLEAN_BASELINE)
    if worst:
        handles += [Line2D([], [], color=MUTED, **ACTUAL_STYLE), Line2D([], [], color=MUTED, **BOUND_STYLE)]
        labels += [ACTUAL_LABEL, TUBE_LABEL]
    else:
        handles += [Line2D([], [], mfc=INK, **W2_POINTS), Line2D([], [], color=MUTED, **BOUND_STYLE)]
        labels += ["paired RMS", KNOWN_LABEL]
    if worst_delta_any:
        handles.append(Line2D([], [], color=MUTED, **WORST_DELTA_STYLE))
        labels.append(WORST_DELTA_LABEL)
    if worst:
        handles.append(Line2D([], [], color=MUTED, **KNOWN_STYLE))
        labels.append(WORST_LABEL)
    if diverged_any:
        handles.append(Line2D([], [], color=MUTED, mec=MUTED, **DIVERGED_STYLE))
        labels.append("envelope diverged")
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=6.2,
               columnspacing=1.4, handlelength=HANDLE, borderaxespad=0.1)
    save(fig, out, name, tight=False)


# the per-step figure: one style per curvature estimate of Theorem 1's envelope, the family colour throughout
STEP_MEASURED = dict(ls="", marker="o", ms=3.0, color=INK, zorder=12)
STEP_STYLES = {                                  # key: (style, marker style, legend label)
    "tube": ({**BOUND_STYLE, "zorder": THM1_ON_TOP}, {}, TUBE_LABEL),
    "realized": ({"ls": ""}, dict(marker="o", ms=4.2, mfc="none", mew=0.8, zorder=11), ACTUAL_LABEL),
    "worst_delta": ({**WORST_DELTA_STYLE, "zorder": THM1_ON_TOP - 1}, {}, WORST_DELTA_LABEL),
    # not drawn: the first-order predicted-segment constant without the tube (withdrawn), and the worst case over
    # delta_k AND Delta c (it starts ~10^3 times the measured deviation and leaves the panel at step 1)
}


def plot_flow_steps(curves, out, name, families=MAIN_SCALE):
    """Theorem 1 along the flow at one matched ||Delta c||_F: per family, at flow steps k = 0..N, the measured
    full-state deviation (E ||delta_k||^2)^(1/2) (black) and Theorem 1's per-step bound ||delta-hat_k|| + r_k >=
    ||delta_k|| (eqs. 36, 40), one recursion under each curvature estimate (STEP_STYLES), as the RMS over draws, on a
    linear axis from 0 (every curve starts at 0 at k = 0: the flows start from the same z_0).
    `curves`: {family: make_context_bound.flow_step_curves(...)}. There is no suptitle, the level goes in the
    caption."""
    if not curves:
        return
    use_style(7.5, 0.7)
    fig, axs = plt.subplots(2, 3, figsize=(TEXTW, 4.1), sharex=True, gridspec_kw=dict(wspace=0.28, hspace=0.3))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.95, bottom=0.22)
    drawn = set()
    for ax, f in zip(axs.flat, families, strict=True):
        c = curves.get(f)
        ax.set_title(PANEL_TITLE[f], fontsize=6.6, pad=2.5, color=INK)
        if c is None:
            ax.set_axis_off()
            continue
        k = np.arange(len(c["measured"]))
        top = max(float(np.max(c[key][np.isfinite(c[key])])) for key in (*STEP_STYLES, "measured")
                  if c.get(key) is not None)
        for key, (style, mark, _) in STEP_STYLES.items():
            if c.get(key) is None:
                continue
            y = np.where(np.isfinite(c[key]), c[key], OFF_PAGE)
            ax.plot(k, y, color=FAMILY_COLOR[f], mec=FAMILY_COLOR[f], **style, **mark)
            drawn.add(key)
        ax.plot(k, c["measured"], **STEP_MEASURED)
        ax.set_ylim(0, top * 1.08)
        ax.set_xlim(-0.3, k[-1] + 0.3)
        ax.set_xticks([0, 5, 10])
        ax.set_xlabel("flow step $k$", fontsize=6.8, labelpad=1.5)
        ax.grid(alpha=0.6, color=GRID, lw=0.5)
        ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.3)
    for row in axs:
        row[0].set_ylabel(r"$\|\delta_k\|$ (flow state, RMS)", fontsize=7)
    handles = [Line2D([], [], **STEP_MEASURED)]
    labels = [r"measured $\|\delta_k\|$"]
    for key, (style, mark, label) in STEP_STYLES.items():
        if key in drawn:
            handles.append(Line2D([], [], color=MUTED, mec=MUTED, **style, **mark))
            labels.append(label)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=6.2,
               columnspacing=1.4, handlelength=HANDLE, borderaxespad=0.1)
    save(fig, out, name, tight=False)
