"""The W2 bound along the flow: at every Euler step k = 1..N the theorem applied to the flow stopped at step k, with S
the executed coordinates of z_k, against the measured W2(P_k, Q_k) and the paired RMS (E ||S delta_k||^2)^(1/2) under
shared noise, for every perturbation family, one figure per size ||Delta o|| (0.01 and 0.05).

B_k is the first-order term at step k plus the nonlinear terms bounded with the curvature constants, with the operator
norms ||S T_{k,l+1}|| and ||sum_{l<k} S T_{k,l+1} J^c_l|| of frame_analysis/operator_norms.step_norms; at k = N it is
the W2 bound of the other figures. The dotted curve is the same bound driven by the true Delta c. Where the envelope
of the nonlinear terms diverges, B_k leaves through the top of its panel: the figure shows at which flow step that
happens, not only whether it does at the end.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator

from .perturbation_scaling import BOUND_STYLE, HALO, KNOWN_STYLE, RMS_STYLE, W2_STYLE, upward
from .style import (
    FAMILY_COLOR,
    GRID,
    INK,
    KNOWN_LABEL,
    MAIN_SCALE,
    MUTED,
    TEXTW,
    bound_label,
    save,
    use_style,
)

SHORT_TITLE = {"ray_brightness": "brightness", "ray_noise": "pixel noise", "ray_wrist_yaw": "wrist yaw",
               "ray_contrast": "contrast", "ray_zoom": "zoom", "ray_gaussian_blur": "Gaussian blur",
               "ray_hue": "hue", "ray_saturation": "saturation", "patch_worst": "worst patch",
               "patch_random": "random patch"}
SIZES = (0.01, 0.05)      # ||Delta o||: one figure each, the smallest size every family resolves and one inside the
                          # linear regime of every family


def pick(conditions, family, size):
    """The condition of `family` nearest to ||Delta o|| = size (within 10%), or None."""
    near = [c for c in conditions.values() if c["family"] == family and c["bound"].get("B_steps") is not None
            and abs(np.log(c["du_norm"] / size)) < 0.1]
    return min(near, key=lambda c: abs(np.log(c["du_norm"] / size)), default=None)


def plot(conditions, out, families=MAIN_SCALE, name="bound_flow_steps", sizes=SIZES):
    """One figure per size, `name`_<size>: a 2 x 3 grid of the families (one row of up to five in the appendix)."""
    for size in sizes:
        plot_size(conditions, out, families, size, f"{name}_{size:g}")


def plot_size(conditions, out, families, size, name):
    cs = {f: pick(conditions, f, size) for f in families}
    families = [f for f in families if cs[f] is not None]
    if not families:
        return
    use_style(7.5, 0.7)
    rows = 2 if len(families) > 3 else 1
    cols = -(-len(families) // rows)
    fig, axs = plt.subplots(rows, cols, figsize=(TEXTW, 3.7 if rows == 2 else 2.2), sharex=True, squeeze=False,
                            gridspec_kw=dict(wspace=0.32, hspace=0.35))
    fig.subplots_adjust(left=0.09, right=0.99, top=0.9 if rows == 2 else 0.84, bottom=0.2 if rows == 2 else 0.34)
    fig.suptitle(fr"$\|\Delta o\|_2={size:g}$", fontsize=7, y=0.995, color=INK)
    for ax in axs.flat[len(families):]:
        ax.set_axis_off()
    drawn = []
    for ax, f in zip(axs.flat, families, strict=False):
        c = cs[f]
        drawn.append(c)
        steps = c["rows"]["1"]["steps"][1:]
        k = np.array([s["k"] for s in steps])
        w2 = np.array([s["w2"] for s in steps])
        rms = np.array([s["true"] for s in steps])
        color = FAMILY_COLOR[f]
        ax.set_yscale("log")
        ax.set_ylim(min(w2[w2 > 0].min(), rms.min()) / 2, rms.max() * 6)   # a bound above it leaves the panel
        ax.plot(k, rms, color=color, **RMS_STYLE)
        b_steps = [upward(v) for v in c["bound"]["B_steps"][1:]]
        ax.plot(k, b_steps, **HALO)
        ax.plot(k, b_steps, color=color, **BOUND_STYLE)
        if c["bound"].get("B_exact_context_steps") is not None and c["bound"].get("exact_context_resolved") is not False:
            e_steps = [upward(v) for v in c["bound"]["B_exact_context_steps"][1:]]
            ax.plot(k, e_steps, **HALO)
            ax.plot(k, e_steps, color=color, **KNOWN_STYLE)
        ax.plot(k, w2, **W2_STYLE)
        ax.set_xticks([1, 5, 10])
        ax.grid(alpha=0.6, color=GRID, lw=0.5)
        ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.3)
        ax.minorticks_off()
        ax.yaxis.set_major_locator(LogLocator(numticks=3))
        ax.set_title(SHORT_TITLE[f], fontsize=6.6, pad=2.5, color=INK)
    for row in axs:
        row[0].set_ylabel("action units", fontsize=6.8)
    for ax in axs[-1]:
        ax.set_xlabel("flow step $k$", fontsize=6.8, labelpad=1.5)
    handles = [Line2D([], [], **W2_STYLE), Line2D([], [], color=MUTED, **RMS_STYLE),
               Line2D([], [], color=MUTED, **BOUND_STYLE)]
    labels = [r"measured $W_2(P_k,Q_k)$", "paired RMS (shared noise)", bound_label(drawn) + " at step $k$"]
    if any(c["bound"].get("B_exact_context_steps") is not None and c["bound"].get("exact_context_resolved") is not False
           for c in drawn):
        handles.append(Line2D([], [], color=MUTED, **KNOWN_STYLE))
        labels.append(KNOWN_LABEL + " at step $k$")
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=6.0,
               columnspacing=1.0, handlelength=2.0, borderaxespad=0.1)
    save(fig, out, name, tight=False)
