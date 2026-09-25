"""The executed-action shift against the measured context change ||Delta c||_F, one colour per family, no bounds.

Every family is sampled at the same ||Delta c||_F values (scripts/run_context_shift), so a vertical cut through the
figure compares families at equal context-change size. The shift is the empirical W2 by optimal assignment, which
on these shared-noise clouds equals the paired RMS in every condition (the assignment re-pairs no draw), so each
family is one line with a marker per size. The figure shows the trends only; the matched numbers are in the table
(scripts/make_context_shift).

The paper's figure is scale="gain": shift / ||Delta c||_F on a zero-based axis against a log ||Delta c||_F, where
the gap between families is a height that reads as their ratio. "loglog" and "linear" are kept for reference: on
log axes that ratio is a thin constant offset, and on linear axes the small sizes collapse onto the origin.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .style import GRID, INK, MUTED, TEXTW, save, use_style

# One panel holds all six families, so every PAIR of colours must stay apart, not only neighbours in a legend. The
# house colours of noise (orange) and saturation (red) fail that check against each other and against blur's
# green (dataviz validate_palette --pairs all). This set passes it: normal-vision floor 15.6, CVD 8.2. It keeps
# the house colours of brightness, contrast, zoom and blur; the marker shapes are the second cue.
COLOR = {"brightness": "#2a78d6", "noise": "#1baf7a", "contrast": "#4a3aa7", "zoom": "#eda100",
         "gaussian_blur": "#008300", "saturation": "#d6409f"}
MARKER = {"brightness": "o", "noise": "s", "contrast": "h", "zoom": "D", "gaussian_blur": "v", "saturation": "^"}
LABEL = {"brightness": "brightness", "noise": "pixel noise", "contrast": "contrast", "zoom": "zoom",
         "gaussian_blur": "Gaussian blur", "saturation": "saturation"}
SCALES = ("gain", "gain_log", "loglog", "linear", "linear_w2")
LOG_Y = ("gain_log", "loglog")
# Synthetic context directions (run_context_directions): not image perturbations, drawn in neutral ink so they read
# as references against the six coloured families. Random ones are grey dashed; the worst direction solid black.
RANDOM_STYLE = dict(color=MUTED, lw=1.0, ls=(0, (4, 2)), zorder=2)
WORST_STYLE = dict(color=INK, lw=1.4, zorder=2)
RANDOM_LABEL = "random context direction"
WORST_LABEL = "worst context direction"
PLATEAU = (0.3, 100.0)    # the ||Delta c||_F range where every family's gain is flat: above it, nonlinearity and clip
GAIN_UNIT = 1e-4


def plateau_gain(rows, family):
    """The family's shift per unit ||Delta c||_F, the median over the PLATEAU range."""
    return float(np.median([r["w2"] / r["dc_fro"] for r in rows
                            if r["family"] == family and PLATEAU[0] <= r["dc_fro"] <= PLATEAU[1]]))


def order(rows):
    """The families present, largest plateau gain first: the legend then lists them in the order the lines stack."""
    present = [f for f in COLOR if any(r["family"] == f for r in rows)]
    return sorted(present, key=lambda f: -plateau_gain(rows, f))


def plot(rows, out, name="context_shift", scale="gain", synthetic=()):
    """`rows`: the non-control rows of run_context_shift's conditions.jsonl; `synthetic`: the rows of
    run_context_directions (families random_s<i> and worst), drawn as references. The worst direction sits about
    three decades above everything else, so it is drawn only on the log-y views and marked off-scale on the others.

    scale="gain": shift / ||Delta c||_F (in units of GAIN_UNIT, from zero) against a log ||Delta c||_F; each
    family's gain is read directly and the gap between families is their ratio. scale="loglog": shift against
    ||Delta c||_F on log axes. scale="linear": the same on linear axes. scale="linear_w2": the raw W2 on a zero-based
    linear axis against a log ||Delta c||_F, the gain view without the division."""
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}, not {scale!r}")
    use_style(8.0, 0.7)
    fig, ax = plt.subplots(figsize=(TEXTW, 2.6))
    fig.subplots_adjust(left=0.1, right=0.99, top=0.97, bottom=0.17)
    gain = scale in ("gain", "gain_log")
    zero = scale in ("gain", "linear_w2")
    families = order(rows)
    for f in families:
        rs = sorted((r for r in rows if r["family"] == f), key=lambda r: r["dc_fro"])
        x = np.array([r["dc_fro"] for r in rs])
        y = np.array([r["w2"] for r in rs]) / (x * GAIN_UNIT if gain else 1.0)
        ax.plot(x, y, color=COLOR[f], lw=1.3, marker=MARKER[f], ms=3.6, mec="white", mew=0.4, zorder=3)
    extra = []
    randoms = sorted({r["family"] for r in synthetic if r["family"].startswith("random")})
    for ref in randoms + (["worst"] if any(r["family"] == "worst" for r in synthetic) else []):
        rs = sorted((r for r in synthetic if r["family"] == ref), key=lambda r: r["dc_fro"])
        x = np.array([r["dc_fro"] for r in rs])
        y = np.array([r["w2"] for r in rs]) / (x * GAIN_UNIT if gain else 1.0)
        if ref == "worst":
            if scale in LOG_Y:
                ax.plot(x, y, **WORST_STYLE)
                extra.append((Line2D([], [], **WORST_STYLE), WORST_LABEL))
            else:
                worst_x, worst_y = x, y
        else:
            ax.plot(x, y, **RANDOM_STYLE)
            if ref == randoms[0]:
                extra.append((Line2D([], [], **RANDOM_STYLE),
                              RANDOM_LABEL + (f" ({len(randoms)} draws)" if len(randoms) > 1 else "")))
    if scale != "linear":
        ax.set_xscale("log")
    if scale in LOG_Y:
        ax.set_yscale("log")
    if zero:
        ax.set_ylim(bottom=0)
    if any(r["family"] == "worst" for r in synthetic) and scale not in LOG_Y:
        top = ax.get_ylim()[1]
        if gain:                        # its gain where it is linear (||Delta c||_F <= 1); it saturates beyond
            text = (rf"$\uparrow$ {WORST_LABEL}: {np.median(worst_y[worst_x <= 1.0]):.0f} $\times 10^{{-4}}$ "
                    r"for $\|\Delta c\|_F \leq 1$, off scale")
        else:
            text = rf"$\uparrow$ {WORST_LABEL}: $W_2$ up to {worst_y.max():.3g}, off scale"
        ax.text(0.985, 0.97, text, transform=ax.transAxes, ha="right", va="top", fontsize=7, color=INK,
                bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none"))
        ax.set_ylim(top=top)
    ax.set_xlabel(r"measured context change $\|\Delta c\|_F$", fontsize=7.5)
    ax.set_ylabel(r"$W_2 / \|\Delta c\|_F$  ($\times 10^{-4}$)" if gain else r"$W_2(P,Q)$ (action units)",
                  fontsize=7.5)
    ax.grid(alpha=0.6, color=GRID, lw=0.5, which="major")
    ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=7)
    handles = [Line2D([], [], color=COLOR[f], lw=1.3, marker=MARKER[f], ms=3.6, mec="white", mew=0.4)
               for f in families] + [h for h, _ in extra]
    labels = [LABEL[f] for f in families] + [label for _, label in extra]
    if extra:                           # families plus references do not fit the corner: a row below the axes
        fig.set_size_inches(TEXTW, 3.0)
        fig.subplots_adjust(bottom=0.27)
        fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7, handlelength=2.2, columnspacing=1.2,
                   borderaxespad=0.1, bbox_to_anchor=(0.5, 0.0), labelcolor=INK)
    else:
        ax.legend(handles, labels, loc="upper left", ncol=2, fontsize=7, handlelength=2.2, columnspacing=1.2,
                  borderaxespad=0.4, labelcolor=INK)
    save(fig, out, name, tight=False)
