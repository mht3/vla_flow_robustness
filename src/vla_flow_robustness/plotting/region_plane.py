"""The clean action distribution and its sublevel sets A_c = {-log p <= c}, on the planes of the leading principal
components of the clean executed chunk (action units): PC1-PC2, PC1-PC3 and PC2-PC3 in one row. The clean
calibration samples are coloured by the smallest set that holds them, decided in all the components the density lives
on (collect_figure_data.REGION_PCS); each set is drawn as the boundary of its projection onto the plane, so every
sample of a set lies inside its curve, and the sets nest. A sanity check of the regions Theorem 2 is evaluated on.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse

from .probability_mass import COVERAGE_RAMP
from .style import FAINT, GRID, INK, MUTED, TEXTW, save, use_style


def plot(plane, out, name="region_pc_plane"):
    use_style(7.5, 0.7)
    pairs = [tuple(p) for p in plane["pairs"]]
    fig, axs = plt.subplots(1, len(pairs), figsize=(TEXTW, 2.05), squeeze=False, gridspec_kw=dict(wspace=0.34))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.98, bottom=0.2)
    pts, member, coverages = plane["points"], plane["member"], [float(q) for q in plane["coverages"]]
    shades = [COVERAGE_RAMP.get(f"{q:g}", MUTED) for q in coverages]
    kind = str(plane["kind"])
    lim = 1.08 * np.abs(pts).max()                              # one range for every panel: equal sizes, one scale
    for ax, (a, b) in zip(axs[0], pairs, strict=True):
        for i, color in list(enumerate(shades))[::-1] + [(len(coverages), FAINT)]:
            sel = member == i
            ax.scatter(pts[sel, a], pts[sel, b], s=1.6, lw=0, color=color, alpha=0.75, zorder=2, rasterized=True)
        for q, color in zip(coverages, shades, strict=True):
            if kind == "kde":                                 # the boundary of the set's projection onto the plane
                ax.contour(plane[f"axis_{a}"], plane[f"axis_{b}"], plane[f"proj_{a}{b}_{q:g}"].T.astype(float),
                           levels=[0.5], colors=[color], linewidths=1.1, zorder=3)
            else:                                             # the shadow ellipse p^T cov^{-1} p <= 2c
                w, v = np.linalg.eigh(plane[f"cov_{a}{b}"])
                r = np.sqrt(2 * float(plane[f"c_{q:g}"]))
                ax.add_patch(Ellipse(plane[f"centre_{a}{b}"], 2 * r * np.sqrt(w[1]), 2 * r * np.sqrt(w[0]),
                                     angle=np.degrees(np.arctan2(v[1, 1], v[0, 1])), fill=False, ec=color, lw=1.1,
                                     zorder=3))
        ax.set_xlabel(f"PC{a + 1} (action units)", fontsize=6.8, labelpad=1.5)
        ax.set_ylabel(f"PC{b + 1}", fontsize=6.8, labelpad=1.0)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal", adjustable="box")             # the same action units on both axes
        ticks = [t for t in (-1.0, -0.5, 0.0, 0.5, 1.0) if abs(t) < lim]
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.grid(alpha=0.6, color=GRID, lw=0.5)
        ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.0, colors=MUTED)
    handles, labels = [], []
    for i, color in enumerate(shades):
        sel = member == i
        handles.append(Line2D([], [], color=color, lw=1.1, marker="o", ms=3.0, mew=0))
        labels.append(f"$A_{{{coverages[0]:g}}}$ ({100 * sel.mean():.0f}%)" if i == 0 else
                      fr"$A_{{{coverages[i]:g}}} \setminus A_{{{coverages[i - 1]:g}}}$ (+{100 * sel.mean():.0f}%)")
    handles.append(Line2D([], [], ls="", marker="o", ms=3.0, mew=0, color=FAINT))
    labels.append(f"outside $A_{{{coverages[-1]:g}}}$ ({100 * np.mean(member == len(coverages)):.0f}%)")
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=6.0,
               columnspacing=1.2, handlelength=1.8, borderaxespad=0.1, labelcolor=INK)
    save(fig, out, name, tight=False)
