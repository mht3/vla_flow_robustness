"""Q(A_c), the share of perturbed executed chunks inside a clean action region, against the size of the perturbation.

The region is a sublevel set A_c = {a : f(a) <= c} with f = -log p for a kernel density estimate on the leading
two principal components of the clean executed chunk (collect_figure_data.REGION_PCS, REGION_DENSITY: level sets of
the data itself; in the chunk's 70 dimensions the near-deterministic coordinates make the Euclidean margin ~0.01 and
Theorem 2 empty at every measured W2, see collect_figure_data.regions_from), fitted to the clean calibration draws
(Section 3.4); one figure per clean coverage (0.7, 0.8, 0.95 by default: the sets nest as the coverage grows). Four series per panel: the Monte Carlo estimate of Q(A_c), Theorem 2 (eq. 60) at the W2 bound B, which needs
only the clean samples' margins and B, the same map at our bound with the true Delta c (no error in the context
estimate, so no backbone-curvature term), and the clean mass P-hat(A_c). The gap between the two maps is what
estimating Delta c by J_VLM Delta o costs in certified mass. While the slacks of B are zero, B is a first-order
prediction and the curve is that prediction carried through the theorem, which style.region_label says on the
figure. The band is the map at the ends of B's bootstrap interval; the Clopper-Pearson bound of the estimate stays
in the data (at 512 draws it is at most 3.7 points below the estimate). An open marker is a condition whose assumed
curvature constant the a posteriori check refuted (a measured eq. 56 ratio, or 2 ||e_c|| / ||Delta o||^2, more than
flow_deviation.TOLERANCE above it).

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
BOUND_STYLE = dict(color=ORANGE, lw=1.2, ls=(0, (6, 3)))                              # at the a priori bound: dashed
KNOWN_STYLE = dict(color=BLUE, lw=1.6, ls=(0, (0.1, 2.2)), dash_capstyle="round")       # at the measured Delta c: dotted
P_A_STYLE = dict(color=FAINT, lw=1.0, ls=(0, (1, 1.2)))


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
        row[0].set_ylabel(r"$\hat Q(A_c)$, % of chunks in $A_c$", fontsize=7)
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
    fig.suptitle(fr"clean region $A_c$ at coverage {float(coverage):g}", fontsize=7, y=0.995, color=INK)
    for ax, f in zip(axs, families, strict=True):
        rs = sorted((r for r in region["rows"] if r["family"] == f and (natural or shown(conditions[r["id"]]))),
                    key=level)
        x = np.array([level(r) for r in rs])
        ax.axhline(100 * region["P_A"], **P_A_STYLE)
        ax.fill_between(x, [100 * r["bound_lo"] for r in rs], [100 * r["bound_hi"] for r in rs], color=bound_color,
                        alpha=0.18, lw=0)                                    # the map at the ends of B's interval
        ax.plot(x, [100 * r["Q"] for r in rs], marker="o", ms=2.4, **Q_STYLE)
        y = [100 * r["bound"] for r in rs]
        ax.plot(x, y, **bound_style)
        known = [r.get("bound_exact_context") if conditions[r["id"]]["bound"].get("exact_context_resolved") is not False
                 else None for r in rs]
        if any(v is not None for v in known):
            y = [np.nan if v is None else 100 * v for v in known]
            ax.plot(x, y, **KNOWN_STYLE)
    if natural:                                 # each physical axis from 0 to its largest level
        for ax, f in zip(axs, families, strict=True):
            levels = [level(r) for r in region["rows"] if r["family"] == f and level(r) > 0]
            du_axis(ax, min(levels), max(levels) * 1.8)
    drawn = [conditions[r["id"]] for r in region["rows"] if r["family"] in families]
    handles = [Line2D([], [], marker="o", ms=2.4, **Q_STYLE), Line2D([], [], **bound_style),
               Line2D([], [], **P_A_STYLE)]
    labels = [fr"Monte Carlo $\hat Q(A_c)$ ({mass['n']} draws)", region_label(drawn),
              fr"clean $\hat P(A_c)={100 * region['P_A']:.0f}$% (level $c$ set for coverage {float(coverage):g})"]
    if any(r.get("bound_exact_context") is not None for r in region["rows"] if r["family"] in families):
        handles.insert(2, Line2D([], [], **KNOWN_STYLE))
        labels.insert(2, r"Theorem 2 at the $W_2$ bound, measured $\Delta c$")
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=6.0,
               columnspacing=1.3, handlelength=2.0, borderaxespad=0.1)
    save(fig, out, name or f"probability_mass_{float(coverage):g}", tight=False)
