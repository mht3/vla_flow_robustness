"""Where the one-step residual is born along the flow: its state, context and mixed parts (eqs. 67-69).

e_k = e^zz_k + e^cc_k + e^zc_k splits the residual of the Euler map into curvature with respect to the flow state,
curvature with respect to the context, and the interaction between the two. These are the LOCAL terms at each step,
so they answer where the linearization loses accuracy; the accumulated effect of the context channel is the subject
of residual_channels, which carries sum_l T_{k,l+1} e^cc_l instead.

In the local regime e^zz scales as ||delta||^2, e^cc as ||Delta c||^2 and e^zc as their product, so on a fixed frame
the three separate as the perturbation grows. Each term keeps its family colour and is told apart by line style and
marker, never by hue; an open marker flags a step whose rms rests on fewer than `trusted_n_eff` of the draws.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator

from ..frame_analysis.conditions import FLOW_STEP_PICKS as PICKS
from .style import FAMILY_COLOR, GRID, INK, MUTED, TEXTW, save, use_style

TERMS = {
    "e_zz": (r"state $e^{zz}_k$", dict(lw=1.2, marker="o", ms=2.5)),
    "e_cc": (r"context $e^{cc}_k$", dict(lw=1.2, ls=(0, (4, 1.6)), marker="^", ms=2.6)),
    "e_zc": (r"mixed $e^{zc}_k$", dict(lw=1.0, ls=(0, (1, 1.4)), marker="s", ms=2.3)),
}
TOTAL_STYLE = dict(lw=1.7)


def level_label(c):
    return {"brightness": f"brightness ×{1 + c['theta']:g}", "noise": f"pixel noise std {c['theta']:g}",
            "wrist_yaw": f"wrist yaw {c['theta']:g}°"}[c["family"]]


def plot(residuals, out, trusted_n_eff=10.0):
    rows = residuals.get("rows", {})
    if not rows:
        return
    use_style()
    fig, axs = plt.subplots(2, len(PICKS), figsize=(TEXTW, 3.3), squeeze=False,
                            gridspec_kw=dict(hspace=0.42, wspace=0.3))
    ys = []
    for j, (family, ids) in enumerate(PICKS.items()):
        for i, cid in enumerate(ids):
            c, ax = rows.get(cid), axs[i, j]
            if c is None:
                ax.set_axis_off()
                continue
            k = np.array([s["k"] for s in c["steps"]])
            ax.plot(k, [s["e_k"] for s in c["steps"]], color="white", lw=TOTAL_STYLE["lw"] + 1.4, zorder=2)
            ax.plot(k, [s["e_k"] for s in c["steps"]], color=INK, zorder=3, **TOTAL_STYLE)
            for key, (_, style) in TERMS.items():
                y = np.array([s[key] for s in c["steps"]], dtype=float)
                ne = np.array([s.get(f"n_eff_{key}", np.nan) for s in c["steps"]], dtype=float)
                ys += [v for v in y if v > 0]
                shown = np.where(y > 0, y, np.nan)
                ax.plot(k, shown, color=FAMILY_COLOR[family], zorder=4, mfc="white", mew=0.8, **style)
                weak = np.isfinite(ne) & (ne < trusted_n_eff) & (y > 0)
                ax.plot(k[weak], shown[weak], ls="", marker=style["marker"], ms=style["ms"] + 1.6,
                        mfc="none", mec=MUTED, mew=0.6, zorder=5)
            ax.set_yscale("log")
            ax.grid(alpha=0.6, color=GRID, which="major", lw=0.6)
            ax.yaxis.set_major_locator(LogLocator(numticks=5))
            ax.tick_params(length=2.5, width=0.6)
            ax.set_xticks([1, 4, 7, 10])
            ax.set_title(level_label(c), fontsize=6.6, pad=2.5, color=INK)
            if i == 1:
                ax.set_xlabel("flow step $k$")
            else:
                ax.tick_params(labelbottom=False)
            if j == 0:
                ax.set_ylabel("action units")
    for ax in axs.flat:
        if ax.has_data() and ys:
            ax.set_ylim(min(ys) / 3, max(ys) * 3)
    handles = [Line2D([], [], color=INK, **TOTAL_STYLE)]
    handles += [Line2D([], [], color=MUTED, mfc="white", mew=0.8, **style) for _, style in TERMS.values()]
    labels = [r"one-step residual $e_k$"] + [name for name, _ in TERMS.values()]
    axs[1, len(PICKS) // 2].legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=2,
                                   fontsize=6.7, handlelength=2.4, columnspacing=1.5)
    save(fig, out, "residual_split")
