"""The cost of not knowing the perturbation's direction: the same W2 bound under two curvature constants.

Both curves are eq. 41 with the same first-order term, the same operator norms and the same backbone term; they
differ only in the flow curvature M_flow of eq. 38:

    best   M_dir   the curvature along the direction the perturbation actually takes, maxed over interpolation
                   points s on the segment x_k + s Delta x_k
    worst  M_ball  the largest singular value of the joint Hessian bilinear map -- the sup over ALL unit joint
                   directions, which ignores which direction we care about

Only the directional bound is PLOTTED: the worst-case one is orders of magnitude above the measurement and would
force the axis to a range on which nothing else is legible. Its values are tabulated beside it instead.

The gap between them is what a directional constant buys. Neither is an a priori certificate: M_dir uses the
realized perturbed trajectory and M_ball is a power-iteration estimate approached from below, so the worst-case
curve is a LOWER estimate of the true worst case and the real gap is at least what is drawn.

Two views of one run, matching the repo's convention: `plot` against ||Delta o|| at the endpoint k = N, and
`plot_steps` against the flow step at fixed ||Delta o||.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator

from .perturbation_scaling import DU, HALO, du_axis
from .style import FAINT, FAMILY_COLOR, FAMILY_MARKER, GRID, INK, MUTED, PANEL_TITLE, TEXTW, save, use_style

# zorder matters: HALO is a white outline at zorder 4, so every data line must sit ABOVE it or it is painted out.
DIR_STYLE = {"ls": (0, (1, 1.2)), "lw": 1.6, "dash_capstyle": "round", "zorder": 6}   # the direction of interest
BALL_STYLE = {"ls": (0, (4, 1.6)), "lw": 1.3, "zorder": 5}                            # worst case: the ball
W2_STYLE = {"ls": "", "marker": "o", "ms": 2.4, "mec": "white", "mew": 0.3, "zorder": 9}   # measured, on top
# One palette and one set of panel titles for the whole paper. This module used to carry a SECOND six-colour
# palette for the same six families; the dataviz validator fails it (#3B7EA1 and #2E7D5B are under the chroma
# floor and read as grey, and #C0504D vs #2E7D5B is Delta E 5.1 under protanopia, below the 6.0 floor), while
# style.FAMILY_COLOR passes every check. A family must also not change colour between two figures of one paper.
PANEL = {f: PANEL_TITLE[f].replace(" direction", "") for f in
         ("ray_brightness", "ray_noise", "ray_contrast", "ray_zoom", "ray_gaussian_blur", "ray_saturation")}
COLOR = {f: FAMILY_COLOR[f] for f in PANEL}


def _panels(n):
    use_style(7.5, 0.7)
    fig, axs = plt.subplots(2, 3, figsize=(TEXTW, 4.0), sharey=True,
                            gridspec_kw=dict(wspace=0.12, hspace=0.42))
    fig.subplots_adjust(left=0.10, right=0.99, top=0.95, bottom=0.17)
    return fig, axs


def _finish(fig, axs, rows, ylabel, legend):
    for row in axs:
        row[0].set_ylabel(ylabel, fontsize=7)
    for ax in axs.flat[len(rows):]:
        ax.set_visible(False)
    fig.legend(*legend, loc="lower center", ncol=3, frameon=False, fontsize=6.8,
               bbox_to_anchor=(0.5, 0.005))


def plot(gap, out, name="direction_gap_observation", ratio=False):
    """B under the DIRECTIONAL constant against ||Delta o||, one panel per family.

    Only the directional curve is drawn. The worst-case-ball bound is 10^2-10^3 times the measured W2 at every
    size, so putting it on the same axis either pushes it off the top or flattens everything else into a line;
    its values go in the companion table (make_gap_figure writes direction_gap_table.csv) instead.

    `gap` is {family: [{du_norm, w2, B_dir, B_ball, ...}, ...]} sorted by du_norm. With `ratio`, plot B_dir / W2,
    where 1 is tight and the floor is 1, never 0 (B >= W2 by Minkowski).
    """
    fams = [f for f in PANEL if f in gap and gap[f]]
    fig, axs = _panels(len(fams))
    # sharey plus one finite 4e30 (Gaussian blur at ||Delta o|| = 20) put every panel on a 36-decade axis, on
    # which the measured W2 of all six families collapses onto a single line. Cap the window at 1e4 x the largest
    # measured shift and let a bound above it leave through the top, which is the house convention elsewhere.
    measured = [r["w2"] for f in fams for r in gap[f] if r["w2"] > 0]
    window = (min(measured) / 3, max(measured) * 1e4) if measured and not ratio else None
    for ax, f in zip(axs.flat[: len(fams)], fams, strict=True):
        rows = gap[f]
        x = [r["du_norm"] for r in rows]
        color = COLOR[f]
        if ratio:                                  # reference lines belong on the ratio view only
            ax.axhline(1.0, color=FAINT, lw=0.9)
            ax.axhline(10.0, color=FAINT, lw=0.8, alpha=0.6)
        else:                                      # W2 goes down FIRST so the bound is drawn on top of it
            ax.plot(x, [r["w2"] for r in rows], color=INK, **W2_STYLE)
        y = [(r["B_dir"] / r["w2"] if ratio else r["B_dir"]) if r.get("B_dir") is not None else np.nan
             for r in rows]
        ax.plot(x, y, **HALO)
        ax.plot(x, y, color=color, **DIR_STYLE)
        # A marker per point: seven sizes carry a constant, and a seven-segment polyline through a curve on a log
        # axis is otherwise indistinguishable from a densely sampled one.
        ax.plot(x, y, ls="", marker=FAMILY_MARKER.get(f, "o"), ms=3.0, mew=0, color=color,
                zorder=DIR_STYLE["zorder"] + 0.5)
        ax.set_yscale("log")
        if window is not None:
            ax.set_ylim(*window)
        if ratio:
            # B_dir/W2 spans 1 to ~6e5 across the families, so the axis needs every decade. The floor is 1, never
            # 0: B >= W2 by Minkowski. Plain numbers up to 100, exponents above, so 1 and 10 stay readable.
            ax.set_ylim(0.8, 2e6)
            ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
            ax.yaxis.set_major_formatter(FuncFormatter(
                lambda v, _: f"{v:g}" if v <= 100 else f"$10^{{{int(round(np.log10(v)))}}}$"))
        du_axis(ax)
        ax.set_xlabel(DU, fontsize=6.8, labelpad=1.5)
        ax.set_title(PANEL[f], fontsize=6.6, pad=2.5, color=INK)
        ax.grid(alpha=0.6, color=GRID, lw=0.5)
        ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.3)
    handles = [Line2D([], [], color=INK, marker="o", ms=3.0, mew=0, **DIR_STYLE)]
    labels = [r"$W_2$ bound, directional curvature"]
    if not ratio:
        handles.append(Line2D([], [], color=INK, **W2_STYLE))
        labels.append(r"measured $W_2$")
    _finish(fig, axs, fams, r"bound / measured $W_2$" if ratio else r"$W_2$ bound on the executed chunk",
            (handles, labels))
    save(fig, out, name)


def plot_steps(steps, out, size, name=None):
    """B under each constant against the flow step k at one ||Delta o||, one panel per family.

    `steps` is {family: {"k": [...], "B_dir": [...], "B_ball": [...], "w2": [...]}}: where along the flow the
    worst-case envelope runs away and the directional one does not.
    """
    fams = [f for f in PANEL if f in steps and steps[f]]
    fig, axs = _panels(len(fams))
    for ax, f in zip(axs.flat[: len(fams)], fams, strict=True):
        s, color = steps[f], COLOR[f]
        for key, style in (("B_ball", BALL_STYLE), ("B_dir", DIR_STYLE)):
            ax.plot(s["k"], s[key], **HALO)
            ax.plot(s["k"], s[key], color=color, **style)
        ax.plot(s["k"], s["w2"], color=INK, **W2_STYLE)
        ax.set_yscale("log")
        ax.set_xlabel("flow step $k$", fontsize=6.8, labelpad=1.5)
        ax.set_title(PANEL[f], fontsize=6.6, pad=2.5, color=INK)
        ax.grid(alpha=0.6, color=GRID, lw=0.5)
        ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.3)
    _finish(fig, axs, fams, r"$W_2$ bound at step $k$",
            ([Line2D([], [], color=MUTED, **BALL_STYLE), Line2D([], [], color=MUTED, **DIR_STYLE),
              Line2D([], [], color=INK, **W2_STYLE)],
             ["worst case: sup over all directions", "best case: the perturbation's own direction",
              r"measured $W_2$"]))
    save(fig, out, name or f"direction_gap_steps_{size:g}")
