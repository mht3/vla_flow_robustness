"""Theorem 1 against the measured shift, with the context change on the x axis: the context-space twin of
perturbation_scaling.plot_observation, one panel per image family.

Per panel, at the 30 matched ||Delta c||_F of run_context_shift: the measured W2 (black line) and the shared-noise
paired RMS (black points on it; the two are equal in every condition here), Theorem 1 with the context change known
(dashed, the family colour; the observation figure's bound style), and the unpaired clean-vs-clean W2 (dash-dot). A
diverged envelope is an open triangle at the top of its panel. Theorem 1 with the context change estimated by
J_VLM Delta o (B_est) is recorded by run_context_bound but not drawn here.

The worst-case figure (`worst`, plot_estimates) compares the curvature estimates instead: Theorem 1 (the tube), the
actual direction, the worst case over delta_k and the worst direction over delta_k and Delta c, each a solid line with
its own colour (ESTIMATE_STYLE, the same in the per-step figures), a line with a dot at every point (solid; dashed for
the two unrestricted estimates), over the measured W2 (solid black, the same dots); no unpaired W2(P, P) floor. A
bound that diverges or leaves the panel runs off the top.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .perturbation_scaling import (
    BASELINE_STYLE,
    BOUND_STYLE,
    DIVERGED_STYLE,
    HANDLE,
    OFF_PAGE,
)
from .style import CLEAN_BASELINE, FAMILY_COLOR, GRID, INK, MAIN_SCALE, MUTED, PANEL_TITLE, TEXTW, save, use_style

# The measured series are translucent and Theorem 1 is drawn over them: where the bound is tight (up to
# ||Delta c||_F ~ 100) its coloured dashes lie on the grey line, so coincidence reads as coincidence.
W2_LINE = dict(color=INK, lw=1.25, alpha=0.45, zorder=8)
W2_POINTS = dict(ls="", marker="o", ms=2.4, color=INK, mec=INK, mew=0.5, alpha=0.45, zorder=9)
THM1_ON_TOP = 10
KNOWN_LABEL = "Theorem 1"
# the curvature estimates, named by what the curvature is taken over (the tube's is Theorem 1 itself)
TUBE_LABEL = "Theorem 1"
ACTUAL_LABEL = "Actual-direction curvature"
WORST_DELTA_LABEL = "Unrestricted state-direction curvature"
WORST_LABEL = "Unrestricted joint-direction curvature"
# The comparison of curvature estimates (the comparison figure and the per-step figures): colour follows the ESTIMATE,
# the same in every panel (the family is the panel), each a line with a POINT dot at every sample, over the measured
# value (solid black, the same dots): solid for the tube and the actual direction, dashed for the two unrestricted
# estimates so they stand apart from the directional ones. Blue, orange and aqua pass the dataviz validator on all
# pairs (CVD dE >= 9.2, normal vision dE >= 16.3); the joint direction is yellow, the palette's weakest partner of
# orange (normal vision dE 13.7), which is acceptable here because the two dashed curves never share a region of a
# panel (the joint direction sits ~10^3 above the rest from the smallest ||Delta c||_F and leaves the top by ~2).
ESTIMATE_STYLE = {                       # key: (label, colour, line style)
    "tube": (TUBE_LABEL, "#2a78d6", "-"),
    "realized": (ACTUAL_LABEL, "#1baf7a", "-"),
    "worst_delta": (WORST_DELTA_LABEL, "#eb6834", "--"),
    "worst_direction": (WORST_LABEL, "#eda100", "--"),
}
POINT = dict(marker="o", ms=2.0, mew=0)
# the main figure: Theorem 1 in the tube estimate's blue in every panel, its lines 25% heavier than the shared styles
THM1_STYLE = {**BOUND_STYLE, "color": ESTIMATE_STYLE["tube"][1], "lw": 1.25 * BOUND_STYLE["lw"], "zorder": THM1_ON_TOP}
FLOOR_STYLE = {**BASELINE_STYLE, "lw": 1.25 * BASELINE_STYLE["lw"]}
ESTIMATE_ROWS = {"tube": ("B_known", "diverged_known"), "realized": ("B_realized", "diverged_realized"),
                 "worst_delta": ("B_worst_delta", "diverged_worst_delta"), "worst_direction": ("B_worst", "diverged_worst")}
ESTIMATE_ORDER = ("worst_direction", "worst_delta", "realized", "tube")     # drawn bottom to top: Theorem 1 last
TARGET_LINE = dict(color=INK, lw=1.25, **POINT, zorder=2)                   # the measured W2, under the bounds


def estimate_style(key, lw=1.0):
    """The line style of one curvature estimate: its colour and line style, a POINT at every sample."""
    _, color, ls = ESTIMATE_STYLE[key]
    return dict(color=color, lw=lw, ls=ls, **POINT, zorder=THM1_ON_TOP + ESTIMATE_ORDER.index(key))


COMPARISON_LW = 1.25     # the comparison figure's lines, 25% heavier than the per-step figures' 


WORST_TOP = 1e2      # the worst-case bound leaves any readable range: the panels stop here and its line runs off the top


def plot(rows, unpaired, out, name="context_bound", families=MAIN_SCALE, worst=False):
    """`rows`: one dict per condition with family ("ray_<f>"), dc_fro, w2, paired_rms, B_known (None when the
    envelope diverged) and diverged_known. `worst` also draws B_worst, Theorem 1 with the worst-case curvature
    (make_context_bound.worst_case_curvature; round dots), and B_worst_delta, the worst case over delta_k alone
    (make_context_bound.worst_delta_curvature; a thin solid line), on panels that stop at WORST_TOP; a curve larger than that,
    or diverged, runs off the top."""
    if worst:
        return plot_estimates(rows, out, name, families)
    use_style(7.5, 0.7)
    fig, axs = plt.subplots(2, 3, figsize=(TEXTW, 4.1), sharey=True, gridspec_kw=dict(wspace=0.12, hspace=0.42))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.95, bottom=0.2)
    measured = [v for r in rows for v in (r["w2"], r["paired_rms"]) if v > 0] + ([unpaired] if unpaired else [])
    lo, hi = min(measured) / 2, max(measured) * 6
    diverged_any = False
    for ax, f in zip(axs.flat, families, strict=True):
        rs = sorted((r for r in rows if r["family"] == f), key=lambda r: r["dc_fro"])
        x = np.array([r["dc_fro"] for r in rs])
        if unpaired:
            ax.axhline(unpaired, **FLOOR_STYLE)
        keep = [r.get("B_known") is not None for r in rs]
        xs, ys = x[keep], np.array([r["B_known"] for r, k in zip(rs, keep, strict=True) if k])
        ax.plot(xs, ys, **THM1_STYLE)
        dead = x[[bool(r.get("diverged_known")) for r in rs]]
        if len(dead):
            diverged_any = True
            ax.plot(dead, np.full(len(dead), hi / 1.6), color=THM1_STYLE["color"], mec=THM1_STYLE["color"],
                    **DIVERGED_STYLE)
        ax.plot(x, [r["w2"] for r in rs], **W2_LINE)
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
    # ncol=2 fills column by column: measured W2, unpaired W2(P, P), paired RMS, Theorem 1
    handles = [Line2D([], [], **W2_LINE)]
    labels = [r"measured $W_2(P,Q)$"]
    if unpaired:
        handles.append(Line2D([], [], **FLOOR_STYLE))
        labels.append(CLEAN_BASELINE)
    handles += [Line2D([], [], mfc=INK, **W2_POINTS), Line2D([], [], **THM1_STYLE)]
    labels += ["paired RMS", KNOWN_LABEL]
    if diverged_any:
        handles.append(Line2D([], [], color=MUTED, mec=MUTED, **DIVERGED_STYLE))
        labels.append("envelope diverged")
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=6.2,
               columnspacing=1.4, handlelength=HANDLE, borderaxespad=0.1)
    save(fig, out, name, tight=False)


def plot_estimates(rows, out, name, families=MAIN_SCALE):
    """Theorem 1 under each curvature estimate (ESTIMATE_STYLE) against the measured W2 (solid black, under
    them), per family, on panels that stop at WORST_TOP: a larger or diverged bound runs off the top. The unpaired
    W2(P, P) floor is not drawn (the author found it distracting). `rows` carry B_known (the tube: Theorem 1),
    B_realized, B_worst_delta and B_worst with their diverged_ flags (make_context_bound.use_estimates); an estimate no
    row has is left out of the legend."""
    use_style(7.5, 0.7)
    fig, axs = plt.subplots(2, 3, figsize=(TEXTW, 4.1), sharey=True, gridspec_kw=dict(wspace=0.12, hspace=0.42))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.95, bottom=0.2)
    lo = min(r["w2"] for r in rows if r["w2"] > 0) / 2
    drawn = set()
    for ax, f in zip(axs.flat, families, strict=True):
        rs = sorted((r for r in rows if r["family"] == f), key=lambda r: r["dc_fro"])
        x = np.array([r["dc_fro"] for r in rs])
        ax.plot(x, [r["w2"] for r in rs], **TARGET_LINE)
        for key in ESTIMATE_ORDER:
            value, diverged = ESTIMATE_ROWS[key]
            y = np.array([OFF_PAGE if r.get(diverged) else np.nan if r.get(value) is None else r[value] for r in rs])
            if np.isfinite(y).any():
                ax.plot(x, y, **estimate_style(key, COMPARISON_LW))
                drawn.add(key)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(lo, WORST_TOP)
        ax.set_xlabel(r"$\|\Delta c\|_F$", fontsize=6.8, labelpad=1.5)
        ax.set_title(PANEL_TITLE[f], fontsize=6.6, pad=2.5, color=INK)
        ax.grid(alpha=0.6, color=GRID, lw=0.5)
        ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.3)
    for row in axs:
        row[0].set_ylabel("action units", fontsize=7)
    # ncol=2 fills column by column: the measured W2 and the two directional estimates (solid), then the two
    # unrestricted ones (dashed), tightest to loosest
    handles, labels = [Line2D([], [], **TARGET_LINE)], [r"measured $W_2(P,Q)$"]
    for key in ("tube", "realized", "worst_delta", "worst_direction"):
        if key in drawn:
            handles.append(Line2D([], [], **estimate_style(key, COMPARISON_LW)))
            labels.append(ESTIMATE_STYLE[key][0])
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=6.2,
               columnspacing=1.4, handlelength=HANDLE, borderaxespad=0.1)
    save(fig, out, name, tight=False)


# the per-step figure: one style per curvature estimate of Theorem 1's envelope, the family colour throughout
STEP_MEASURED = dict(color=INK, lw=1.0, **POINT, zorder=2)
STEP_ESTIMATES = ("tube", "realized", "worst_delta")
# not drawn: the worst case over delta_k AND Delta c (it starts ~10^3 times the measured deviation and leaves the panel
# at step 1)


def plot_flow_steps(curves, out, name, families=MAIN_SCALE):
    """Theorem 1 along the flow at one matched ||Delta c||_F: per family, at flow steps k = 0..N, the measured
    full-state deviation (E ||delta_k||^2)^(1/2) (black) and Theorem 1's per-step bound ||delta-hat_k|| + r_k >=
    ||delta_k|| (eqs. 36, 40), one recursion under each curvature estimate (ESTIMATE_STYLE), as the RMS over draws, on a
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
        top = max(float(np.max(c[key][np.isfinite(c[key])])) for key in (*STEP_ESTIMATES, "measured")
                  if c.get(key) is not None)
        for key in reversed(STEP_ESTIMATES):                 # Theorem 1 on top
            if c.get(key) is None:
                continue
            ax.plot(k, np.where(np.isfinite(c[key]), c[key], OFF_PAGE), **estimate_style(key))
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
    for key in STEP_ESTIMATES:
        if key in drawn:
            handles.append(Line2D([], [], **estimate_style(key)))
            labels.append(ESTIMATE_STYLE[key][0])
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=6.2,
               columnspacing=1.4, handlelength=HANDLE, borderaxespad=0.1)
    save(fig, out, name, tight=False)


# plot_levels: Theorem 1 solid with a dot at every level (the author's request), in the tube estimate's blue
LEVELS_THM1_STYLE = {**THM1_STYLE, "ls": "-", **POINT, "ms": 2.6}
OFF_SCALE_STYLE = dict(ls="", marker="^", ms=4.0, mew=0, color=THM1_STYLE["color"], clip_on=False,
                       zorder=THM1_ON_TOP + 1)


def plot_levels(panels, out, name, dc_max=500.0, y_max=2.0):
    """Theorem 1 against the measured shift on LINEAR axes, a panel per perturbation of one task, all on the one y
    range [0, y_max]: the measured W2 translucent black with the paired RMS as its dots (the main figure's styles),
    Theorem 1 solid blue with a dot at every level, on top, broken at a diverged envelope (an open triangle at the
    top). A Theorem 1 value above y_max runs off the top and is a blue triangle on the top edge, its value below it.
    `panels` [(title, rows)], rows as run_example_bound's (dc_fro, w2, paired_rms, B, None where the envelope
    diverged, and diverged); a panel without rows is left blank."""
    use_style(7.5, 0.7)
    fig, axs = plt.subplots(2, 3, figsize=(TEXTW, 3.5), sharex=True, sharey=True,
                            gridspec_kw=dict(wspace=0.12, hspace=0.3))
    fig.subplots_adjust(left=0.075, right=0.99, top=0.94, bottom=0.17)
    diverged_any = off_scale_any = False
    for ax, (title, rows) in zip(axs.flat, panels, strict=True):
        ax.set_title(title, fontsize=7.2, pad=2.5, color=INK)
        if not rows:
            ax.set_axis_off()
            continue
        rs = sorted(rows, key=lambda r: r["dc_fro"])
        x = np.array([r["dc_fro"] for r in rs])
        b = np.array([np.nan if r["B"] is None else r["B"] for r in rs])
        ax.plot(x, b, **LEVELS_THM1_STYLE)
        over = np.isfinite(b) & (b > y_max)
        if over.any():
            off_scale_any = True
            ax.plot(x[over], np.full(over.sum(), y_max), **OFF_SCALE_STYLE)
            for xv, bv in zip(x[over], b[over], strict=True):
                ax.annotate(f"{float(f'{bv:.2g}'):g}", (xv, y_max), xytext=(0, -4), textcoords="offset points",
                            ha="center", va="top", fontsize=6.2, color=MUTED)   # 2 significant figures, under the title
        dead = x[[bool(r.get("diverged")) for r in rs]]
        if len(dead):
            diverged_any = True
            ax.plot(dead, np.full(len(dead), y_max), color=THM1_STYLE["color"], mec=THM1_STYLE["color"],
                    clip_on=False, **DIVERGED_STYLE)
        ax.plot(x, [r["w2"] for r in rs], **W2_LINE)
        ax.plot(x, [r["paired_rms"] for r in rs], mfc=INK, clip_on=False, **W2_POINTS)     # whole dots at the origin
        ax.set_xlim(0, 1.04 * dc_max)
        ax.set_ylim(0, y_max)
        ax.set_xticks(np.linspace(0, dc_max, 6))
        ax.grid(alpha=0.6, color=GRID, lw=0.5)
        ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.6)
    for ax in axs[-1]:
        ax.set_xlabel(r"$\|\Delta c\|_F$", fontsize=7.2, labelpad=1.5)
    for row in axs:
        row[0].set_ylabel("action shift", fontsize=7.2)
    handles = [Line2D([], [], **W2_LINE), Line2D([], [], mfc=INK, **W2_POINTS), Line2D([], [], **LEVELS_THM1_STYLE)]
    labels = [r"measured $W_2(P,Q)$", "paired RMS", KNOWN_LABEL]
    if off_scale_any:
        handles.append(Line2D([], [], **{**OFF_SCALE_STYLE, "clip_on": True}))
        labels.append(f"{KNOWN_LABEL} above {y_max:g}")
    if diverged_any:
        handles.append(Line2D([], [], color=MUTED, mec=MUTED, **DIVERGED_STYLE))
        labels.append("envelope diverged")
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=len(handles), fontsize=6.8,
               columnspacing=1.6, handlelength=HANDLE, borderaxespad=0.1)
    save(fig, out, name, tight=False)
