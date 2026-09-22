"""How far the executed action distribution moves as a perturbation grows, against the W2 bound, one panel per
perturbation family.

Five quantities per panel, all measured on the same draws so a panel never mixes sample sizes:

    W2(P, Q)                    optimal-assignment distance between the clean and perturbed executed chunks
    paired RMS                  (E ||S delta_N||^2)^(1/2) under shared noise, the cost of one coupling and so an upper
                                bound on W2; over every measured condition it exceeds W2 by at most 1.3%, the median
                                by nothing, so the two coincide on the page
    W2 bound                    B = first-order term + the nonlinear terms bounded with the curvature constants, as
                                the collector records it (style.bound_label names it); a diverged envelope leaves
                                through the top of the panel
    bound with true Delta c     the same bound driven by the measured Delta c instead of Delta c-hat = J_VLM Delta o,
                                so without the backbone-curvature term: the gap to the W2 bound is what estimating the
                                context displacement costs
    unpaired W2(P, P)           W2 between two independent clean samples of the same size: the noise of an unpaired
                                comparison, which the shared-noise pairing resolves far below (down to the float32
                                floor of the run, under which a W2 dot is drawn hollow)

plot() draws the image operators in their own physical units (brightness factor, pixel-noise std, wrist yaw in
degrees) and the two patch directions in ||Delta o||; plot_observation() draws the same five families at the sizes
||Delta o|| common to every family, down to the linear regime the 8-bit operators cannot reach.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .style import (
    CLEAN_BASELINE,
    DU_MAX,
    DU_SMALL,
    FAINT,
    FAMILY_COLOR,
    GRID,
    INK,
    KNOWN_LABEL,
    MAIN_SCALE,
    MUTED,
    PANEL_TITLE,
    TEXTW,
    bound_label,
    du_axis,
    save,
    shown,
    use_style,
)

DU = r"$\|\Delta o\|_2$"
PANELS = {                # family: (x label, ticks)
    "brightness": ("brightness factor $-$ 1", (0.05, 0.4, 1.5)),
    "noise": ("pixel-noise std", (0.01, 0.1, 0.6)),
    "wrist_yaw": ("wrist yaw (deg)", (0.1, 1.0, 10.0)),
    "patch_worst": (DU, (0.001, 0.1, 10)),
    "patch_random": (DU, (0.001, 0.1, 10)),
}
PHYSICAL = tuple(PANELS)
BOUND_STYLE = dict(lw=1.2, ls=(0, (6, 3)), zorder=5)            # long dashes: the a priori bound
KNOWN_STYLE = dict(lw=1.6, ls=(0, (0.1, 2.2)), dash_capstyle="round", zorder=6)   # round dots, on top: measured Delta c
RMS_STYLE = dict(lw=3.2, alpha=0.3, zorder=7)   # a translucent band above the bounds, so it stays visible on them, with a
HALO = dict(color="white", lw=2.6, zorder=4)     # white halo, so a bound that coincides with W2 is still seen
W2_STYLE = dict(ls="", marker="o", ms=2.4, color=INK, mec="white", mew=0.3, zorder=9)   # above the band
BASELINE_STYLE = dict(color=MUTED, lw=0.9, ls=(0, (6, 2, 1, 2)))      # dash-dot: unlike the band and both bounds
OFF_PAGE = 1e30           # where a diverged bound is drawn: through the top of the panel


def level(c):
    """The family's own scale, 0 at the clean frame: brightness factor - 1, noise std, yaw degrees; ||Delta o|| for a
    direction."""
    if c["family"].startswith(("patch", "ray")):
        return c["du_norm"]
    return c["theta"]


def bound_curve(ax, x, values, color, style):
    """A stored bound per condition as one line, on a white halo so it stays visible where it lies on the measured
    shift; a diverged bound (None) is drawn off the top of the panel."""
    y = [upward(v) for v in values]
    ax.plot(x, y, **HALO)
    ax.plot(x, y, color=color, **style)


def upward(v):
    """A stored bound as a number to draw: a diverged one (None) is drawn off the top of the panel."""
    return OFF_PAGE if v is None else v


PREDICTION_LABELS = (r"$W_2$ prediction (all $M=0$)", r"prediction, true $\Delta c$ ($M=0$)")


def curves(c, prediction):
    """The two dashed/dotted values of a condition: the W2 bound and our bound with the true Delta c, or with every
    curvature constant set to 0 (prediction) the first-order terms they are built on, row 0 (Delta c-hat) and row 1
    (the measured Delta c)."""
    if prediction:
        return c["bound"]["first_order"], c["rows"]["1"]["endpoint"]["first_order"]
    exact = c["bound"].get("B_exact_context")
    if c["bound"].get("exact_context_resolved") is False:   # the measured Delta c is within ten backbone noise floors
        exact = np.nan
    return c["bound"]["B"], exact


def prediction_limit(cs, tol=0.1, start=0.1):
    """The first measured size >= `start` at which the first-order prediction (the first term of eq. 47, the M = 0
    curve) leaves the measured W2 by more than `tol`, or None. Every panel runs to DU_SMALL..DU_MAX = 1e-2..250, a
    little past where the prediction gives out on every family, so the panels match and the gap between the
    prediction and the bound figure is the curvature terms. Sizes under `start` are not tested: there the weakest
    direction's measured W2 still carries the float32 noise of the backbone (brightness, ~20% at 1e-2)."""
    for c in cs:
        if c["theta"] >= start * (1 - 1e-3) and c["w2"] > 0 and abs(c["bound"]["first_order"] / c["w2"] - 1) > tol:
            return c["du_norm"]
    return None


def decade_ticks(lo, hi):
    """Every other power of ten inside [lo, hi], from the lowest: three or four labels on a narrow log axis."""
    e = np.arange(np.ceil(np.log10(lo)), np.floor(np.log10(hi)) + 1)
    return 10.0 ** e[::2]


def plot_families(conditions, floor, out, name, families, x_of, shared_x, prediction=False):
    """One panel per family. shared_x: the common ||Delta o|| axis, drawn 2 x 3 with the legend in the sixth cell and
    each panel's x fitted to its family (the patches start at 0.001, the directions reach 500), so the small sizes
    where the bound tracks W2 get the width; otherwise a 1 x 5 row in each family's physical units."""
    use_style(7.5, 0.7)
    families = [f for f in families if any(c["family"] == f and c["w2"] > 0 for c in conditions.values())]
    drawn = [c for c in conditions.values() if c["family"] in families and c["w2"] > 0
             and (not shared_x or shown(c))]
    measured = [v for c in drawn for v in (c["w2"], c["paired_rms"]) if v > 0]
    if np.isfinite(floor) and floor > 0:
        measured.append(floor)
    if shared_x:
        full = len(families) > 5                # six panels: the legend goes below instead of in the spare cell
        fig, axs = plt.subplots(2, 3, figsize=(TEXTW, 4.1 if full else 3.6), sharey=True,
                                gridspec_kw=dict(wspace=0.12, hspace=0.42))
        fig.subplots_adjust(left=0.085, right=0.99, top=0.95, bottom=0.2 if full else 0.08)
        panels, spare = axs.flat[: len(families)], axs.flat[len(families):]
    else:
        fig, axs = plt.subplots(1, len(families), figsize=(TEXTW, 2.25), sharey=True, squeeze=False,
                                gridspec_kw=dict(wspace=0.12))
        fig.subplots_adjust(left=0.085, right=0.99, top=0.9, bottom=0.36)
        panels, spare = axs[0], []
    known = False
    for ax, f in zip(panels, families, strict=True):
        cs = sorted((c for c in drawn if c["family"] == f), key=x_of)
        x, color = [x_of(c) for c in cs], FAMILY_COLOR[f]
        if np.isfinite(floor):
            ax.axhline(floor, **BASELINE_STYLE)
        ax.set_yscale("log")
        ax.set_ylim(min(measured) / 2, max(measured) * 6)       # a bound above it leaves through the top
        ax.plot(x, [c["paired_rms"] for c in cs], color=color, **RMS_STYLE)
        bound, exact = zip(*(curves(c, prediction) for c in cs), strict=True)
        bound_curve(ax, x, bound, color, BOUND_STYLE)
        if any(v is not None and v == v for v in exact):
            known = True
            bound_curve(ax, x, [np.nan if v is None else v for v in exact], color, KNOWN_STYLE)
        ax.plot(x, [c["w2"] for c in cs], **W2_STYLE)
        du_axis(ax, *((DU_SMALL, DU_MAX) if shared_x else (min(x), max(x) * 1.8)))
        ax.set_xlabel(DU if shared_x else PANELS[f][0], fontsize=6.8, labelpad=1.5)
        ax.set_title(PANEL_TITLE[f], fontsize=6.6, pad=2.5, color=INK)
        ax.grid(alpha=0.6, color=GRID, lw=0.5)
        ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.3)
    for row in (axs if shared_x else axs[:1]):
        row[0].set_ylabel("action units", fontsize=7)
    handles = [Line2D([], [], **W2_STYLE), Line2D([], [], color=MUTED, **RMS_STYLE),
               Line2D([], [], color=MUTED, **BOUND_STYLE)]
    labels = [r"measured $W_2(P,Q)$", "paired RMS (shared noise)",
              PREDICTION_LABELS[0] if prediction else bound_label(drawn)]
    if known:
        handles.append(Line2D([], [], color=MUTED, **KNOWN_STYLE))
        labels.append(PREDICTION_LABELS[1] if prediction else KNOWN_LABEL)
    handles.append(Line2D([], [], **BASELINE_STYLE))
    labels.append(CLEAN_BASELINE)
    for ax in spare:
        ax.set_axis_off()
    if len(spare):                              # the free sixth cell holds the legend
        spare[0].legend(handles, labels, loc="center left", fontsize=6.2, handlelength=1.8, handletextpad=0.6,
                        borderaxespad=0.0, bbox_to_anchor=(-0.08, 0.5))
    else:
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3 if len(labels) <= 4 else 2,
                   fontsize=6.2, columnspacing=1.4, handlelength=2.2, borderaxespad=0.1)
    save(fig, out, name, tight=False)


def plot(conditions, floor, out):
    plot_families(conditions, floor, out, "perturbation_scaling", PHYSICAL, level, shared_x=False)


def plot_ratio(conditions, out, families=MAIN_SCALE, name="bound_ratio"):
    """B / W2 for the a priori bound and the bound with the measured Delta c against ||Delta o||, one panel per
    family: 1 is tight, and the size at which each curve leaves 1 is where the bound starts to diverge from the
    measurement."""
    use_style(7.5, 0.7)
    families = [f for f in families if any(c["family"] == f and c["w2"] > 0 for c in conditions.values())]
    if not families:
        return
    full = len(families) > 5                    # six panels: the legend goes below instead of in the spare cell
    fig, axs = plt.subplots(2, 3, figsize=(TEXTW, 4.0 if full else 3.6), sharey=True,
                            gridspec_kw=dict(wspace=0.12, hspace=0.42))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.95, bottom=0.16 if full else 0.08)
    panels, spare = axs.flat[: len(families)], axs.flat[len(families):]
    known = False
    for ax, f in zip(panels, families, strict=True):
        cs = sorted((c for c in conditions.values() if c["family"] == f and c["w2"] > 0 and shown(c)),
                    key=lambda c: c["du_norm"])
        x, color = [c["du_norm"] for c in cs], FAMILY_COLOR[f]
        ax.axhline(1.0, color=FAINT, lw=0.9)
        ax.axhline(10.0, color=FAINT, lw=0.8, alpha=0.6)
        for key, style in (("B", BOUND_STYLE), ("B_exact_context", KNOWN_STYLE)):
            y = [upward(c["bound"].get(key)) / c["w2"]
                 if (c["bound"].get(key) is not None or key == "B")
                 and not (key == "B_exact_context" and c["bound"].get("exact_context_resolved") is False) else np.nan
                 for c in cs]
            if key == "B_exact_context" and all(v != v for v in y):
                continue
            known |= key == "B_exact_context"
            ax.plot(x, y, **HALO)
            ax.plot(x, y, color=color, **style)
        ax.set_yscale("log")
        ax.set_ylim(0.5, 300)
        ax.set_yticks([1, 10, 100])
        du_axis(ax)
        ax.set_xlabel(DU, fontsize=6.8, labelpad=1.5)
        ax.set_title(PANEL_TITLE[f], fontsize=6.6, pad=2.5, color=INK)
        ax.grid(alpha=0.6, color=GRID, lw=0.5)
        ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.3)
    for row in axs:
        row[0].set_ylabel(r"bound / measured $W_2$", fontsize=7)
    handles = [Line2D([], [], color=MUTED, **BOUND_STYLE)]
    labels = [bound_label([c for c in conditions.values() if c["family"] in families and shown(c)])]
    if known:
        handles.append(Line2D([], [], color=MUTED, **KNOWN_STYLE))
        labels.append(KNOWN_LABEL)
    handles += [Line2D([], [], color=FAINT, lw=0.9), Line2D([], [], color=FAINT, lw=0.8, alpha=0.6)]
    labels += ["ratio 1: tight", "ratio 10 (light line)"]
    for ax in spare:
        ax.set_axis_off()
    if len(spare):
        spare[0].legend(handles, labels, loc="center left", fontsize=6.2, handlelength=1.8, handletextpad=0.6,
                        borderaxespad=0.0, bbox_to_anchor=(-0.08, 0.5))
    else:
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=6.2,
                   columnspacing=1.2, handlelength=2.2, borderaxespad=0.1)
    save(fig, out, name, tight=False)


def plot_observation(conditions, floor, out, prediction=False, families=MAIN_SCALE, name=None):
    """prediction: every curvature constant set to 0, so the two curves are the first-order predictions of W2 (row 0
    with Delta c-hat, row 1 with the true Delta c) rather than bounds; the gap between this figure and the bound
    figure is what the curvature terms cost, the gap to W2 what the linearization misses."""
    name = name or "perturbation_scaling_observation" + ("_prediction" if prediction else "")
    plot_families(conditions, floor, out, name, families, lambda c: c["du_norm"], shared_x=True, prediction=prediction)
