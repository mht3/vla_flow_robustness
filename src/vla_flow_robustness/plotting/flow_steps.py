"""The recursion along the flow: the true deviation, the first-order term and the accumulated residual per step."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from ..frame_analysis.conditions import FLOW_STEP_PICKS as PICKS
from .style import FAMILY_COLOR, GRID, INK, MUTED, TEXTW, save, use_style

RESIDUAL_STYLE = dict(lw=1.2, marker="o", ms=2.5, mfc="white", mew=0.8)


def level_label(c):
    return {"brightness": f"brightness ×{1 + c['theta']:g}", "noise": f"pixel noise std {c['theta']:g}",
            "wrist_yaw": f"wrist yaw {c['theta']:g}°"}[c["family"]]


def plot(summary, out):
    use_style()
    fig, axs = plt.subplots(2, len(PICKS), figsize=(TEXTW, 3.1), squeeze=False,
                            gridspec_kw=dict(hspace=0.3, wspace=0.28))
    for j, (family, ids) in enumerate(PICKS.items()):
        for i, cid in enumerate(ids):
            c = summary[cid]
            row = c["rows"]["1"]
            steps = row["steps"][1:]
            k = np.array([s["k"] for s in steps])
            S, Z, E = (np.array([s[key] for s in steps]) for key in ("true", "first_order", "residual"))
            ax = axs[i, j]
            ax.plot(k, S, color=INK, lw=1.8)
            ax.plot(k, Z, color=FAMILY_COLOR[family], lw=1.5, ls=(0, (4, 1.6)))
            ax.plot(k, np.where(E > 0, E, np.nan), color=FAMILY_COLOR[family], **RESIDUAL_STYLE)
            ax.set_yscale("log")
            ax.grid(alpha=0.6, color=GRID, which="major", lw=0.6)
            ax.tick_params(length=2.5, width=0.6)
            ax.set_ylim(min(S.min(), Z.min(), E[E > 0].min(initial=S.min())) / 3, max(S.max(), Z.max()) * 3)
            ax.set_xticks([1, 4, 7, 10])
            ax.text(0.04, 0.96, level_label(c), transform=ax.transAxes, fontsize=6.6, va="top", color=INK)
            ax.text(0.96, 0.05, fr"$\rho={row['endpoint']['rho']:.2f}$", transform=ax.transAxes, fontsize=6.4,
                    ha="right", color=MUTED)
            if i == 1:
                ax.set_xlabel("flow step $k$")
            else:
                ax.tick_params(labelbottom=False)
            if j == 0:
                ax.set_ylabel("action units")
    handles = [Line2D([], [], color=INK, lw=1.8), Line2D([], [], color=MUTED, lw=1.5, ls=(0, (4, 1.6))),
               Line2D([], [], color=MUTED, **RESIDUAL_STYLE)]
    labels = [r"true $(\mathbb{E}\|\Pi\delta_k\|^2)^{1/2}$",
              r"first order $(\mathbb{E}\|\Pi\,\Sigma_{\ell<k} T_{k,\ell+1}J^c_\ell\Delta c\|^2)^{1/2}$",
              r"residual $(\mathbb{E}\|\Pi\,\Sigma_{\ell<k} T_{k,\ell+1}e_\ell\|^2)^{1/2}$"]
    axs[1, len(PICKS) // 2].legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=2,
                                   fontsize=6.7, handlelength=2.4, columnspacing=1.5)
    save(fig, out, "flow_steps")
