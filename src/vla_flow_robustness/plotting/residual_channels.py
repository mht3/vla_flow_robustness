"""Where the first-order residual of the bound comes from, per flow step.

Row 1's accumulated residual splits exactly into the context curvature sum_l T_{k,l+1} e^cc_l, which rows 1 and 2
differ by, and the state-side pair sum_l T_{k,l+1} (e^zz_l + e^zc_l) that row 2 still misses
(robustness_bound/flow_deviation.residual_channels). Both come from a finished run_flow_steps; splitting the state
pair into its own two terms needs the extra evaluation v(z'_k | c), so that line is absent until it is measured.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from ..frame_analysis.conditions import FLOW_STEP_PICKS as PICKS
from .style import FAMILY_COLOR, GRID, INK, MUTED, TEXTW, save, use_style

TOTAL_STYLE = dict(lw=1.7)
CONTEXT_STYLE = dict(lw=1.2, ls=(0, (4, 1.6)), marker="^", ms=2.6, mfc="white", mew=0.7)
STATE_STYLE = dict(lw=1.2, marker="o", ms=2.5, mfc="white", mew=0.8)


def level_label(c):
    return {"brightness": f"brightness ×{1 + c['theta']:g}", "noise": f"pixel noise std {c['theta']:g}",
            "wrist_yaw": f"wrist yaw {c['theta']:g}°"}[c["family"]]


def plot(summary, out):
    if not any("channels" in c for c in summary.values()):
        return                          # a run collected before residual_channels existed: no figure, not a blank one
    use_style()
    fig, axs = plt.subplots(2, len(PICKS), figsize=(TEXTW, 3.1), squeeze=False,
                            gridspec_kw=dict(hspace=0.3, wspace=0.28))
    ys = []
    for j, (family, ids) in enumerate(PICKS.items()):
        for i, cid in enumerate(ids):
            c = summary.get(cid)
            ax = axs[i, j]
            if c is None or "channels" not in c:
                ax.set_axis_off()
                continue
            ch = c["channels"][1:]
            k = np.array([s["k"] for s in ch])
            total, ctx, state = (np.array([s[key] for s in ch])
                                 for key in ("total", "context_curvature", "state_pair"))
            ys += [v for v in (*total, *ctx, *state) if v > 0]
            ax.plot(k, total, color=INK, **TOTAL_STYLE)
            ax.plot(k, np.where(ctx > 0, ctx, np.nan), color=FAMILY_COLOR[family], **CONTEXT_STYLE)
            ax.plot(k, np.where(state > 0, state, np.nan), color=FAMILY_COLOR[family], **STATE_STYLE)
            ax.set_yscale("log")
            ax.grid(alpha=0.6, color=GRID, which="major", lw=0.6)
            ax.tick_params(length=2.5, width=0.6)
            ax.set_xticks([1, 4, 7, 10])
            ax.text(0.04, 0.96, level_label(c), transform=ax.transAxes, fontsize=6.6, va="top", color=INK)
            if i == 1:
                ax.set_xlabel("flow step $k$")
            else:
                ax.tick_params(labelbottom=False)
            if j == 0:
                ax.set_ylabel("action units")
    for ax in axs.flat:
        if ax.has_data():
            ax.set_ylim(min(ys) / 3, max(ys) * 3)
    handles = [Line2D([], [], color=INK, **TOTAL_STYLE), Line2D([], [], color=MUTED, **CONTEXT_STYLE),
               Line2D([], [], color=MUTED, **STATE_STYLE)]
    labels = [r"residual $(\mathbb{E}\|\Pi\,\Sigma_\ell T_{k,\ell+1}e_\ell\|^2)^{1/2}$",
              r"context curvature $e^{cc}_\ell$",
              r"state pair $e^{zz}_\ell + e^{zc}_\ell$"]
    axs[1, len(PICKS) // 2].legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=2,
                                   fontsize=6.7, handlelength=2.4, columnspacing=1.5)
    save(fig, out, "residual_channels")
