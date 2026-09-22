"""How unevenly the clean flow amplifies a displacement, per study frame.

||S T_{N,0} w|| over random unit tangents w and the clean draws (frame_analysis/state_gain) is a clean-side
quantity: no perturbed observation enters it. What matters is not how large it gets but how few draws carry it, so
each tangent is summarised by the participation ratio of its gains, n_eff = (sum g^2)^2 / sum g^4 — the same
statistic that flags a point in summary_first_order_validation, and a stable one, unlike the maximum, which is an
order statistic that swings by an order of magnitude between tangents of one frame. A frame whose gain concentrates
on a handful of draws is one whose first-order rms will too.
"""

import matplotlib.pyplot as plt
import numpy as np

from .style import GRID, INK, MUTED, TEXTW, save, use_style
from .summary_frames import frame_label


def gain_n_eff(norm):
    """Participation ratio of the endpoint gains, per tangent: [tangents] from norm [tangents, N+1, draws]."""
    w = np.asarray(norm, dtype=np.float64)[:, -1] ** 2
    return w.sum(1) ** 2 / (w**2).sum(1)


def plot(gains, frames, out):
    """gains: {frame: norm [tangents, N+1, draws]} as run_state_gain writes it."""
    use_style(7.5, 0.7)
    names = [f for f in frames if f in gains]
    fig, ax = plt.subplots(figsize=(0.62 * TEXTW, 2.2))
    fig.subplots_adjust(left=0.17, right=0.99, top=0.93, bottom=0.26)
    draws = None
    for i, f in enumerate(names):
        ne = gain_n_eff(gains[f])
        draws = np.asarray(gains[f]).shape[2]
        ax.plot(np.full(len(ne), i) + np.linspace(-0.09, 0.09, len(ne)), ne, ls="", marker="o", ms=2.6,
                mfc="white", mew=0.7, mec=MUTED, zorder=2)
        ax.plot(i, np.median(ne), ls="", marker="_", ms=13, color=INK, mew=1.4, zorder=3)
    if draws:
        ax.axhline(draws, color=GRID, lw=0.8, zorder=1)
        ax.text(0.01, draws, f"all {draws} draws", fontsize=5.6, color=MUTED, va="bottom", ha="left",
                transform=ax.get_yaxis_transform())
        ax.axhline(1.0, color=GRID, lw=0.8, zorder=1)
        ax.text(0.01, 1.0, "one draw", fontsize=5.6, color=MUTED, va="bottom", ha="left",
                transform=ax.get_yaxis_transform())
    ax.set_yscale("log")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([frame_label(f).replace(", ", "\n") for f in names], fontsize=5.8, linespacing=1.15)
    ax.set_ylabel(r"$n_{\mathrm{eff}}$ of $\|\S T_{N,0}w\|$", fontsize=6.8)
    ax.set_xlim(-0.4, len(names) - 0.4)
    ax.grid(alpha=0.6, color=GRID, lw=0.5, axis="y")
    ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.2)
    fig.text(0.5, 0.035, "one marker per random tangent; bar is the median", ha="center", fontsize=5.8, color=MUTED)
    save(fig, out, "summary_state_gain", tight=False)
