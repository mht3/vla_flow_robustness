"""What each linearization leaves out: the relative error of the nested first-order rows against the measured
deviation, rms(S(delta_hat - delta)) / rms(S delta), at the sizes ||Delta o|| common to every family.

    row 0   a priori: Delta c-hat = J_VLM Delta o, clean state Jacobian          (frame_analysis/apriori)
    row 1   the exact Delta c, linearized in the flow                           (frame_analysis/flow_steps)
    row 2   the exact context forcing phi_k, clean state Jacobian
    row 3   the exact forcing, state Jacobian at z_k under c'

Each row removes one approximation, so the gap between two neighbours is the error that approximation costs: row 0 to
row 1 the linearization of the backbone, row 1 to row 2 the curvature of the flow in the context, and what row 2
still misses is the flow's curvature in its state. On a log axis of distances these rows are indistinguishable; as
relative errors they are factors apart.

A point is left out where its residual rms(S(delta_hat - delta)) is within twice the float32 floor of its row, measured
at ||Delta o|| = 1e-4 along the same direction (the collector's "floors"): there the relative error rises as
||Delta o|| -> 0 because the residual stops shrinking with the perturbation, not because the linearization worsens.
Rows 2 and 3 share row 1's forward pass and are left out wherever it is.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .style import (
    FAINT,
    GRID,
    INK,
    MAIN_SCALE,
    PANEL_TITLE,
    TEXTW,
    du_axis,
    ramp,
    save,
    shown,
    use_style,
)

DASH = {"0": "-", "1": "-", "2": "-", "3": (0, (3, 1.2))}           # row 3 dashed: rows 2 and 3 nearly coincide
ERROR_IS_SHIFT = dict(color=INK, lw=0.7)
TEN_PERCENT = dict(color=FAINT, lw=1.0, ls=(0, (1, 1.2)))
ROWS = {"0": (r"a priori, $\widehat{\Delta c}=J_{\mathrm{VLM}}\Delta o$ (eq. 54)", "o"),
        "1": (r"exact $\Delta c$ (eq. 63)", "^"),
        "2": (r"exact context forcing $\phi_k$ (eq. 64)", "s"),
        "3": (r"exact forcing, $J^z_k$ under $c'$", "D")}


def resolved(c, row, floors):
    """Whether the row's residual clears twice the float32 floor of its direction. Rows 2 and 3 have no floor of
    their own; they share row 1's forward pass, so their residual must clear row 1's floor, as must row 1's."""
    floor = floors.get(c["family"], {}).get(row if row in ("0", "1") else "1")
    own = floor is None or c["rows"][row]["endpoint"]["residual"] >= 2 * floor
    return own if row in ("0", "1") else own and resolved(c, "1", floors)


def plot(conditions, floors, out, families=MAIN_SCALE, name="first_order_ablation"):
    use_style(7.5, 0.7)
    present = {c["family"] for c in conditions.values()}
    families = [f for f in families if f in present]
    if not families:
        return
    rows = [r for r in ROWS if any(r in c["rows"] for c in conditions.values())]
    shades = dict(zip(rows, ramp(INK, len(rows))[::-1], strict=True))          # row 0 darkest
    grid = 2 if len(families) > 5 else 1
    fig, axs = plt.subplots(grid, -(-len(families) // grid), figsize=(TEXTW, 3.9 if grid == 2 else 2.35),
                            sharey=True, sharex=True, squeeze=False, gridspec_kw=dict(wspace=0.1, hspace=0.45))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.94 if grid == 2 else 0.91, bottom=0.22 if grid == 2 else 0.37)
    for ax in axs.flat[len(families):]:
        ax.set_axis_off()
    for ax, f in zip(axs.flat, families, strict=False):
        cs = sorted((c for c in conditions.values() if c["family"] == f and shown(c)),
                    key=lambda c: c["du_norm"])
        x = np.array([c["du_norm"] for c in cs])
        for r in rows[::-1]:
            y = np.array([c["rows"][r]["endpoint"]["rel"] if r in c["rows"] and resolved(c, r, floors)
                          else np.nan for c in cs])
            ax.plot(x, y, lw=1.5 if r == rows[0] else 1.0, ls=DASH[r], color=shades[r], marker=ROWS[r][1], ms=2.6,
                    mew=0)
        ax.axhline(1.0, **ERROR_IS_SHIFT)
        ax.axhline(0.1, **TEN_PERCENT)
        ax.set_yscale("log")
        ax.set_ylim(4e-4, 30)
        du_axis(ax, step=1 if grid == 2 else 2)
        ax.set_title(PANEL_TITLE[f], fontsize=6.4, pad=2.5, color=INK)
        ax.set_xlabel(r"$\|\Delta o\|_2$", fontsize=6.8, labelpad=1.5)
        ax.grid(alpha=0.6, color=GRID, lw=0.5)
        ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.3)
    for row in axs:
        row[0].set_ylabel(r"rms$\,\|S(\hat\delta_N-\delta_N)\|$ / rms$\,\|S\delta_N\|$", fontsize=7)
    handles = [Line2D([], [], color=shades[r], marker=ROWS[r][1], ms=2.6, mew=0, ls=DASH[r],
                      lw=1.5 if r == rows[0] else 1.0) for r in rows]
    handles += [Line2D([], [], **ERROR_IS_SHIFT), Line2D([], [], **TEN_PERCENT)]
    labels = [ROWS[r][0] for r in rows] + ["relative error 1 (100%)", "10% error"]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=6.0,
               columnspacing=1.2, handlelength=2.0, borderaxespad=0.1)
    save(fig, out, name, tight=False)
