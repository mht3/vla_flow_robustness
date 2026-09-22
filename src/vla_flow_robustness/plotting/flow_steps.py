"""The comparison of Section 4.2 along the flow: per Euler step k, the measured W2(P_k, Q_k) of the executed
coordinates, the paired RMS under shared noise that bounds it, and the recorded bound B_k = first-order term + slacks
per step (row 0 of run_apriori where it exists; style.bound_label names it). Where the linearization holds the three
coincide; where they part is where, along the flow, the bound stops tracking the shift.
The nonlinear residual itself is the subject of residual_channels and residual_split."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from ..frame_analysis.conditions import FLOW_STEP_PICKS as PICKS
from .style import FAMILY_COLOR, GRID, INK, MUTED, TEXTW, first_order_label, save, use_style

RMS_STYLE = dict(lw=1.6)
BOUND_STYLE = dict(lw=1.3, ls=(0, (4, 1.6)))
W2_STYLE = dict(ls="", marker="o", ms=2.6, color=INK, zorder=4)


def level_label(c):
    return {"brightness": f"brightness ×{1 + c['theta']:g}", "noise": f"pixel noise std {c['theta']:g}",
            "wrist_yaw": f"wrist yaw {c['theta']:g}°"}[c["family"]]


def plot(summary, out):
    use_style()
    fig, axs = plt.subplots(2, len(PICKS), figsize=(TEXTW, 3.2), squeeze=False,
                            gridspec_kw=dict(hspace=0.42, wspace=0.3))
    for j, (family, ids) in enumerate(PICKS.items()):
        for i, cid in enumerate(ids):
            c, ax = summary.get(cid), axs[i, j]
            if c is None:
                ax.set_axis_off()
                continue
            steps = c["rows"]["1"]["steps"][1:]
            k = np.array([s["k"] for s in steps])
            rms, first = np.array([s["true"] for s in steps]), np.array(c["bound"]["steps"][1:])
            ax.plot(k, rms, color=FAMILY_COLOR[family], **RMS_STYLE)
            ax.plot(k, first, color=FAMILY_COLOR[family], **BOUND_STYLE)
            if "w2" in steps[0]:
                ax.plot(k, [s["w2"] for s in steps], **W2_STYLE)
            ax.set_yscale("log")
            ax.grid(alpha=0.6, color=GRID, which="major", lw=0.6)
            ax.tick_params(length=2.5, width=0.6)
            ax.set_ylim(min(rms.min(), first.min()) / 2, max(rms.max(), first.max()) * 2)
            ax.set_xticks([1, 4, 7, 10])
            ax.set_title(level_label(c), fontsize=6.6, pad=2.5, color=INK)
            if i == 1:
                ax.set_xlabel("flow step $k$")
            else:
                ax.tick_params(labelbottom=False)
            if j == 0:
                ax.set_ylabel("action units")
    handles = [Line2D([], [], **W2_STYLE), Line2D([], [], color=MUTED, **RMS_STYLE),
               Line2D([], [], color=MUTED, **BOUND_STYLE)]
    drawn = [summary[cid] for ids in PICKS.values() for cid in ids if cid in summary]
    labels = [r"measured $W_2(P_k,Q_k)$", r"paired RMS $(\mathbb{E}\|S\delta_k\|^2)^{1/2}$", first_order_label(drawn)]
    axs[1, len(PICKS) // 2].legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.4), ncol=2,
                                   fontsize=6.7, handlelength=2.4, columnspacing=1.5)
    save(fig, out, "flow_steps")
