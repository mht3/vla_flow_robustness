"""Every perturbation family on one shared axis of input size, with the measured W2(P, Q) of each: how far the action
distribution moves per unit of that size, family by family. The horizontal line is the Clean Noise Baseline, W2
between two independent clean samples: the noise of an unpaired comparison, which the shared-noise pairing resolves
far below.

Where the common-scale sweep was run its five families are the ones drawn, since they sit at the same sizes; the
natural-unit sweeps of the same families would only double them.
"""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .style import (
    CLEAN_BASELINE,
    COMMON_SCALE,
    FAINT,
    FAMILY_COLOR,
    FAMILY_LABEL,
    FAMILY_MARKER,
    GRID,
    TEXTW,
    save,
    use_style,
)

BASELINE_STYLE = dict(color=FAINT, lw=0.9)


def series(conditions, key):
    """Per family, its conditions with a measured x and a nonzero shift, in x order; the common-scale families where
    they exist, else every family."""
    out = {}
    for c in conditions.values():
        if c.get(key, 0) > 0 and c["w2"] > 0:
            out.setdefault(c["family"], []).append(c)
    if any(f.startswith("ray_") for f in out):
        out = {f: out[f] for f in COMMON_SCALE if f in out}
    return {f: sorted(s, key=lambda c: c[key]) for f, s in out.items()}


def plot_against(conditions, floor, out, key, xlabel, name):
    use_style(7.5, 0.7)
    rows = series(conditions, key)
    fig, ax = plt.subplots(figsize=(TEXTW, 2.3))
    fig.subplots_adjust(left=0.095, right=0.985, top=0.985, bottom=0.3)
    for f, s in rows.items():
        ax.plot([c[key] for c in s], [c["w2"] for c in s], ls="", marker=FAMILY_MARKER[f], ms=3.2, mew=0,
                color=FAMILY_COLOR[f], zorder=4)
    ax.axhline(floor, **BASELINE_STYLE)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylabel(r"$W_2$ (action units)", fontsize=7)
    ax.set_xlabel(xlabel, fontsize=7, labelpad=1.5)
    ax.grid(alpha=0.6, color=GRID, lw=0.5)
    ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.5)
    handles = [Line2D([], [], color=FAMILY_COLOR[f], marker=FAMILY_MARKER[f], ms=3.2, mew=0, ls="") for f in rows]
    handles.append(Line2D([], [], **BASELINE_STYLE))
    labels = [FAMILY_LABEL[f] for f in rows] + [CLEAN_BASELINE]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=5.9,
               columnspacing=1.0, handlelength=1.8, borderaxespad=0.1)
    save(fig, out, name, tight=False)
