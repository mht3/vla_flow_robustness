"""Q(A_τ), the share of perturbed executed chunks inside a clean action region, against the size of the perturbation.

The region is a sublevel set A_τ = {a : f(a) <= c} with f = -log p for a kernel density estimate on the leading
collect_figure_data.REGION_PCS principal components of the clean executed chunk (collect_figure_data.REGION_PCS, REGION_DENSITY: level sets of
the data itself; in the chunk's 70 dimensions the near-deterministic coordinates make the Euclidean margin ~0.01 and
Theorem 2 empty at every measured W2, see collect_figure_data.regions_from), fitted to the clean calibration draws
(Section 3.4); one figure per clean coverage (0.7, 0.8, 0.95 by default: the sets nest as the coverage grows). Four series per panel: the Monte Carlo estimate of Q(A_τ), Theorem 2 (eq. 60) at the W2 bound B, which needs
only the clean samples' margins and B, the same map at our bound with the true Delta c (no error in the context
estimate, so no backbone-curvature term), and the clean mass P-hat(A_τ). The gap between the two maps is what
estimating Delta c by J_VLM Delta o costs in certified mass. While the slacks of B are zero, B is a first-order
prediction and the curve is that prediction carried through the theorem, which style.region_label says on the
figure. The band is the map at the ends of B's bootstrap interval; the Clopper-Pearson bound of the estimate stays
in the data (at 512 draws it is at most 3.7 points below the estimate).

The Theorem 2 curves exist only at the sizes that carry a curvature constant (seven of thirty on spatial_t0, none
at all on the appendix families), so each carries a marker per point and neither appears in the legend unless it
was drawn. NOT drawn: the a posteriori refutation of a curvature constant (style.violated). It is recorded per
condition and no figure reads it; the README's claim that a refuted point is drawn hollow is not true of this
figure or of any other.

plot() draws the families on the common axis ||Delta o|| (or the physical ones, by `families`).
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .perturbation_scaling import PANELS, level
from .style import (
    BLUE,
    FAINT,
    GRID,
    INK,
    MAIN_SCALE,
    MUTED,
    ORANGE,
    PANEL_TITLE,
    TEXTW,
    du_axis,
    region_label,
    save,
    shown,
    use_style,
)

COVERAGE_RAMP = {"0.7": "#f0956a", "0.8": "#d95926", "0.95": "#9e3a12"}   # one hue, light -> dark (validated):
                                                                            # the region figure's shells
Q_STYLE = dict(color=INK, lw=1.4)
# COLOUR COLLISION, noted not fixed here: ORANGE is the pixel-noise family and BLUE the brightness family in every
# other figure, so in those two panels the reader sees the family's own colour standing for a different series.
# Changing it is a paper-wide palette decision; flagged for the figure committee.
BOUND_STYLE = dict(color=ORANGE, lw=1.2, ls=(0, (6, 3)))                              # at the a priori bound: dashed
KNOWN_STYLE = dict(color=BLUE, lw=1.6, ls=(0, (0.1, 2.2)), dash_capstyle="round")       # at the measured Delta c: dotted
# Theorem 2 at B exists only where B does -- seven of the thirty sizes on this frame. Without a marker per point the
# curve reads as a densely sampled one.
BOUND_MARK = dict(marker="o", ms=2.8, mew=0.0)
KNOWN_MARK = dict(marker="o", ms=2.4, mew=0.0)
P_A_STYLE = dict(color=FAINT, lw=1.0, ls=(0, (1, 1.2)))
# The measured-budget figure. Theorem 2 needs only a number that upper-bounds W2(P, Q); Theorem 1's B is one such
# number, but so is anything measured, and the two say very different things about the theorem itself.
#
# ONE measured curve, not two. The optimal assignment re-pairs no draw in 263 of this frame's 284 conditions, and
# where it does the two budgets differ by at most 6.3e-5 relative (worst: noise_0.6, then ray_noise_500) -- five
# significant figures, invisible at any plotted scale. Drawing both would be one curve under another.
# The near-equality also makes this budget CONSTRUCTIVE: it is, to that precision, the cost of an explicit
# coupling, so it estimates a quantity that upper-bounds the population W2 rather than only the empirical
# optimal-transport value, which an optimal-assignment number on its own would not. It remains a point estimate
# of that quantity, not a one-sided confidence bound on it.
W2_STYLE = dict(color=ORANGE, lw=1.4, ls=(0, (6, 3)), zorder=3)


def families_drawn(rows, natural, wanted=None):
    present = {r["family"] for r in rows}
    if wanted is None:
        wanted = tuple(PANELS) if natural else MAIN_SCALE
    return [f for f in wanted if f in present]


def family_axes(families, natural):
    """A 1 x n row for up to five panels, a 2 x 3 grid for six (the main paper's families)."""
    rows = 2 if len(families) > 5 else 1
    cols = -(-len(families) // rows)
    fig, axs = plt.subplots(rows, cols, figsize=(TEXTW, 3.9 if rows == 2 else 2.3), sharey=True,
                            sharex=not natural, squeeze=False,
                            gridspec_kw=dict(wspace=0.1, hspace=0.45))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.9 if rows == 2 else 0.86, bottom=0.24 if rows == 2 else 0.38)
    for ax in axs.flat[len(families):]:
        ax.set_axis_off()
    for ax, f in zip(axs.flat, families, strict=False):
        if natural:
            label = PANELS[f][0]
        else:
            label = r"$\|\Delta o\|_2$"
            du_axis(ax, step=1 if rows == 2 else 2)
            ax.set_title(PANEL_TITLE[f], fontsize=6.4, pad=2.5, color=INK)
        ax.set_xlabel(label, fontsize=6.8, labelpad=1.5)
        ax.set_ylim(-3, 103)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(alpha=0.6, color=GRID, lw=0.5)
        ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.3)
    for row in axs:
        row[0].set_ylabel(r"$\hat Q(A_\tau)$, % of chunks in $A_\tau$", fontsize=7)
    return fig, list(axs.flat[: len(families)])


def plot(mass, conditions, out, coverage="0.95", natural=False, name=None, families=None):
    """One figure for the region of clean coverage `coverage` (a key of mass["regions"]); `families` restricts the
    panels (the extra rays, for the appendix)."""
    use_style(7.5, 0.7)
    region = mass["regions"][coverage]
    families = families_drawn(region["rows"], natural, families)
    if not families:
        return
    fig, axs = family_axes(families, natural)
    bound_color = ORANGE                       # colour follows the series, the same in every coverage figure
    bound_style = BOUND_STYLE
    drew_bound, drew_known = [], []            # only a series that was DRAWN may appear in the legend
    fig.suptitle(fr"clean region $A_\tau$ at coverage {float(coverage):g}", fontsize=7, y=0.995, color=INK)
    for ax, f in zip(axs, families, strict=True):
        rs = sorted((r for r in region["rows"] if r["family"] == f and (natural or shown(conditions[r["id"]]))),
                    key=level)
        x = np.array([level(r) for r in rs])
        ax.axhline(100 * region["P_A"], **P_A_STYLE)
        ax.plot(x, [100 * r["Q"] for r in rs], marker="o", ms=2.4, **Q_STYLE)
        # Only the sizes with a curvature constant carry a bound; the rest are null/NaN. Each curve is drawn on
        # its OWN x-subset, or the finite points sit isolated between gaps and no segment ever connects them.
        def finite_pairs(values, xs=x):
            out = [(xi, v) for xi, v in zip(xs, values, strict=True)
                   if v is not None and not (isinstance(v, float) and np.isnan(v))]
            return ([p[0] for p in out], [p[1] for p in out])

        xb, yb = finite_pairs([r["bound"] for r in rs])
        xlo, ylo = finite_pairs([r["bound_lo"] for r in rs])
        xhi, yhi = finite_pairs([r["bound_hi"] for r in rs])
        if xlo and xlo == xhi:
            ax.fill_between(xlo, [100 * v for v in ylo], [100 * v for v in yhi],
                            color=bound_color, alpha=0.18, lw=0)             # the map at the ends of B's interval
        if xb:
            ax.plot(xb, [100 * v for v in yb], **bound_style)
            ax.plot(xb, [100 * v for v in yb], ls="", color=bound_color, **BOUND_MARK)
            drew_bound.append(True)
        known = [r.get("bound_exact_context") if conditions[r["id"]]["bound"].get("exact_context_resolved") is not False
                 else None for r in rs]
        xk, yk = finite_pairs(known)
        if xk:
            ax.plot(xk, [100 * v for v in yk], **KNOWN_STYLE)
            ax.plot(xk, [100 * v for v in yk], ls="", color=KNOWN_STYLE["color"], **KNOWN_MARK)
            drew_known.append(True)
    if natural:                                 # each physical axis from 0 to its largest level
        for ax, f in zip(axs, families, strict=True):
            levels = [level(r) for r in region["rows"] if r["family"] == f and level(r) > 0]
            du_axis(ax, min(levels), max(levels) * 1.8)
    drawn = [conditions[r["id"]] for r in region["rows"] if r["family"] in families]
    handles = [Line2D([], [], marker="o", ms=2.4, **Q_STYLE)]
    labels = [fr"Monte Carlo $\hat Q(A_\tau)$ ({mass['n']} draws)"]
    # The appendix families carry no curvature constant, so Theorem 2 at B has nothing to draw there. It was
    # still listed in the legend, which advertised a curve that is not on the page.
    if drew_bound:
        handles.append(Line2D([], [], **bound_style, **BOUND_MARK))
        labels.append(region_label(drawn))
    if drew_known:
        handles.append(Line2D([], [], **KNOWN_STYLE, **KNOWN_MARK))
        labels.append(r"Theorem 2 at the $W_2$ bound, measured $\Delta c$")
    handles.append(Line2D([], [], **P_A_STYLE))
    labels.append(
        fr"clean $\hat P(A_\tau)={100 * region['P_A']:.0f}$% (level $c$ set for coverage {float(coverage):g})")
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=6.0,
               columnspacing=1.3, handlelength=2.0, borderaxespad=0.1)
    save(fig, out, name or f"probability_mass_{float(coverage):g}", tight=False)


def plot_measured_budget(mass, conditions, out, coverage="0.95", natural=False, name=None, families=None):
    """Theorem 2 at a MEASURED budget, against the Monte Carlo mass it has to stay under.

    The companion figure `plot` reads Theorem 2 at the a priori bound B of Theorem 1, which is vacuous on this
    frame above ||Delta o|| ~ 5 and so says nothing about Theorem 2 itself. Here the budget is the measured W2
    instead, so the gap that remains is the theorem's own conservatism, and it is drawn at every size `shown()`
    admits rather than at the seven that carry a curvature constant.

    The curve is a lower bound on Q(A_τ) and sits below the Monte Carlo estimate at all 289 rows of every
    coverage; that is an empirical regularity on 512 draws, not a guarantee, since both sides are estimates. The
    margin is as small as 1.4 points at the smallest perturbations, where it is inside the Clopper-Pearson band
    of Q-hat itself.
    """
    use_style(7.5, 0.7)
    region = mass["regions"][coverage]
    families = families_drawn(region["rows"], natural, families)
    if not families:
        return
    fig, axs = family_axes(families, natural)
    fig.suptitle(fr"clean region $A_\tau$ at coverage {float(coverage):g}, Theorem 2 at a measured budget",
                 fontsize=7, y=0.995, color=INK)
    for ax, f in zip(axs, families, strict=True):
        rs = sorted((r for r in region["rows"] if r["family"] == f and (natural or shown(conditions[r["id"]]))),
                    key=level)
        x = np.array([level(r) for r in rs])
        ax.axhline(100 * region["P_A"], **P_A_STYLE)
        ax.plot(x, [100 * r["bound_at_w2"] for r in rs], **W2_STYLE)
        ax.plot(x, [100 * r["Q"] for r in rs], marker="o", ms=2.4, **Q_STYLE)
    if natural:
        for ax, f in zip(axs, families, strict=True):
            levels = [level(r) for r in region["rows"] if r["family"] == f and level(r) > 0]
            du_axis(ax, min(levels), max(levels) * 1.8)
    handles = [Line2D([], [], marker="o", ms=2.4, **Q_STYLE), Line2D([], [], **W2_STYLE),
               Line2D([], [], **P_A_STYLE)]
    labels = [fr"Monte Carlo $\hat Q(A_\tau)$ ({mass['n']} draws)",
              r"Theorem 2 at the measured $\hat W_2$",
              fr"clean $\hat P(A_\tau)={100 * region['P_A']:.0f}$%"]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.035), ncol=3, fontsize=6.0,
               columnspacing=1.3, handlelength=2.0, borderaxespad=0.1)
    # What the budget is and what it is not. It is measured, so this figure is not a prospective certificate; it
    # isolates the theorem's own conservatism from the a priori bound that feeds it in the companion figure.
    fig.text(0.5, 0.008, r"$\hat W_2$ is the shared-noise coupling's cost to within $6\times10^{-5}$, so it is "
                         r"measured, not a priori.", ha="center", fontsize=5.9, color=MUTED)
    save(fig, out, name or f"probability_mass_{float(coverage):g}_true", tight=False)
