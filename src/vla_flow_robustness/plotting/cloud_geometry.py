"""The executed chunk on the clean cloud's PC1 and PC2 (in clean-cloud sd): shared-noise arrows, and the arrows left
after removing the common translation."""

import matplotlib.pyplot as plt
import numpy as np

from ..robustness_bound.geometry import Whitener, common_translation
from .style import ARROW_COLOR, CLEAN_DOT, FAINT, PERTURBED_DOT, save, use_style

PANELS = {
    "brightness": [(f"brightness ×{v:g}", f"aug_brightness_both_+{v:g}") for v in (1.05, 1.1, 1.15, 1.2, 1.4, 1.8)],
    "wrist_yaw": [(f"wrist yaw {v:g}°", f"cam_wrist_yaw_+{v:g}") for v in (0.5, 1, 2, 5, 10, 20)],
}
NAMES = {"brightness": "cloud_geometry_brightness", "wrist_yaw": "cloud_geometry_wrist"}
N_ARROWS, NCOL = 70, 4


def plot_family(clouds, family, out):
    use_style(6.5, 0.6, edge=FAINT)
    clean = clouds["clean"]
    whiten = Whitener(clean)
    pc_clean = whiten(clean)
    panels = PANELS[family]
    perts = {cid: clouds[cid] for _, cid in panels}
    pcs = {cid: whiten(a) for cid, a in perts.items()}
    resid = {cid: pcs[cid] - whiten(clean + (a - clean).mean(0)) for cid, a in perts.items()}
    lim = max(np.abs(np.concatenate([pc_clean, *pcs.values()])).max(), 1.0) * 1.06
    rlim = max(np.abs(np.concatenate([pc_clean, *resid.values()])).max(), 1.0) * 1.06
    amp = max(1, int(round(0.5 * lim / max(max(np.abs(r).max() for r in resid.values()), 1e-9))))
    nrow = int(np.ceil(2 * len(panels) / NCOL))
    fig, axes = plt.subplots(nrow, NCOL, figsize=(5.5, 5.5 * (1.2 * nrow) / NCOL), squeeze=False)
    sub = np.linspace(0, len(clean) - 1, N_ARROWS).astype(int)
    for i, (label, cid) in enumerate(panels):
        disp, share = common_translation(clean, perts[cid])
        d = perts[cid] - clean
        left = float(np.median(np.linalg.norm(d - d.mean(0), axis=1)))
        row, col = divmod(2 * i, NCOL)
        ax = axes[row][col]
        ax.scatter(pc_clean[:, 0], pc_clean[:, 1], s=1.2, color=CLEAN_DOT, alpha=0.45, lw=0)
        ax.scatter(pcs[cid][:, 0], pcs[cid][:, 1], s=1.2, color=PERTURBED_DOT, alpha=0.45, lw=0)
        for j in sub:
            ax.annotate("", xy=pcs[cid][j], xytext=pc_clean[j],
                        arrowprops=dict(arrowstyle="->", color="#333", lw=0.3, alpha=0.7))
        ax.set_title(f"{label}\nshift {disp:.2f}, {100 * share:.0f}% common", fontsize=6.0, pad=2)
        style_axes(ax, lim, xlabel=row == nrow - 1, ylabel=col == 0)
        ax = axes[row][col + 1]
        ax.scatter(pc_clean[:, 0], pc_clean[:, 1], s=1.2, color=CLEAN_DOT, alpha=0.45, lw=0)
        for j in sub:
            ax.annotate("", xy=pc_clean[j] + amp * resid[cid][j], xytext=pc_clean[j],
                        arrowprops=dict(arrowstyle="->", color=ARROW_COLOR[family], lw=0.4, alpha=0.9))
        ax.set_title(f"common shift removed\narrows ×{amp}, {left:.3f} left", fontsize=6.0, pad=2)
        style_axes(ax, rlim, xlabel=row == nrow - 1, ylabel=False)
    fig.tight_layout(pad=0.3, w_pad=0.4, h_pad=0.6)
    save(fig, out, NAMES[family])


def style_axes(ax, lim, xlabel, ylabel):
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    ax.tick_params(labelsize=5.5, length=2, pad=1)
    if xlabel:
        ax.set_xlabel("PC1 (clean cloud sd)", fontsize=6.0, labelpad=1)
    if ylabel:
        ax.set_ylabel("PC2 (clean cloud sd)", fontsize=6.0, labelpad=1)


def plot(clouds, out):
    for family in PANELS:
        plot_family(clouds, family, out)
