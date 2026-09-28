"""Theorem 1 against the measured shift for a few perturbations of one camera at a few ||Delta c||_F: one panel per
perturbation, the context change on the x axis (run_example_bound's rows).

Per panel: the measured W2 of the executed chunk (black line, a dot at every input) and Theorem 1's bound
B = T1 + T3 with the context change known and the tube curvature (dashed, the perturbation's colour, over a white halo
so a bound that meets W2 is still seen), both on log axes shared across the panels. A diverged bound has no point.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .perturbation_scaling import BOUND_STYLE, HALO, HANDLE
from .style import GRID, INK, MUTED, TEXTW, save, use_style

W2_LINE = dict(color=INK, lw=1.2, marker="o", ms=2.6, mew=0, zorder=8)
MARK = dict(marker="o", ms=2.6, mew=0)


def plot(panels, out, name):
    """`panels` [(title, colour, rows)], each row a run_example_bound condition (dc_fro, w2, B; B None: diverged)."""
    use_style(7.5, 0.7)
    fig, axs = plt.subplots(1, len(panels), figsize=(TEXTW, 2.1), sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.88, bottom=0.34, wspace=0.12)
    for ax, (title, colour, rows) in zip(axs[0], panels, strict=True):
        rows = sorted(rows, key=lambda r: r["dc_fro"])
        x = np.array([r["dc_fro"] for r in rows])
        b = np.array([np.nan if r["B"] is None else r["B"] for r in rows])
        ax.plot(x, [r["w2"] for r in rows], **W2_LINE)
        ax.plot(x, b, **HALO)
        ax.plot(x, b, color=colour, **BOUND_STYLE, **MARK)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title, fontsize=6.6, pad=3, color=INK)
        ax.set_xlabel(r"$\|\Delta c\|_F$", fontsize=6.8, labelpad=1.5)
        ax.grid(alpha=0.6, color=GRID, lw=0.5)
        ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.0, colors=MUTED)
    axs[0][0].set_ylabel("shift of the executed chunk", fontsize=6.8)
    handles = [Line2D([], [], **W2_LINE), Line2D([], [], color=MUTED, **BOUND_STYLE, **MARK)]
    labels = [r"measured $W_2(P, Q)$", r"Theorem 1, $B = T_1 + T_3$ (tube curvature; the panel's colour)"]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=6.2,
               columnspacing=1.6, handlelength=HANDLE, borderaxespad=0.1, labelcolor=INK)
    save(fig, out, name, tight=False)
