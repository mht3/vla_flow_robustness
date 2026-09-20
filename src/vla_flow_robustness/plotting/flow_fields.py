"""Streamlines of the velocity field on the clean executed chunk's PC1 x PC2 plane at three flow steps, clean and
perturbed, shaded by how much the perturbation changed the field."""

import matplotlib.pyplot as plt
import numpy as np

from ..frame_analysis.conditions import FIELD_ROWS
from ..robustness_bound.geometry import field_change, radius
from .style import CLEAN_DOT, MUTED, PERTURBED_DOT, TEXTW, save

ROWS = list(zip(["clean", *FIELD_ROWS], ["clean image (reference)", "brightness ×1.2 (both cameras)",
                                         "pixel noise std 0.02", "wrist camera yaw 2°"], strict=True))
LEFT, RIGHT, TOP, BOTTOM, WS, HS = 0.075, 0.9, 0.965, 0.05, 0.06, 0.06


def plot(data, out):
    plt.rcdefaults()
    a, b, u1, u2, mu, lo, hi = (data[k] for k in ("a", "b", "u1", "u2", "mu", "lo", "hi"))
    na, nb = int(data["na"]), int(data["nb"])
    A, B = a.reshape(nb, na), b.reshape(nb, na)
    v_clean = data["v/clean"].astype(np.float32)
    K = v_clean.shape[0]
    clean = data["cloud/clean"]
    R = radius(clean)
    basis = np.stack([u1, u2])
    pc_clean = (clean - mu) @ basis.T
    cols = [0, K // 2, K - 1]
    w, h = hi - lo
    panel_w = TEXTW * (RIGHT - LEFT) / (3 + 2 * WS)
    fig_h = panel_w * h / w * (len(ROWS) + (len(ROWS) - 1) * HS) / (TOP - BOTTOM)
    fig, axes = plt.subplots(len(ROWS), len(cols), figsize=(TEXTW, fig_h))
    fig.subplots_adjust(left=LEFT, right=RIGHT, top=TOP, bottom=BOTTOM, wspace=WS, hspace=HS)
    for r, (ctx, label) in enumerate(ROWS):
        v = data[f"v/{ctx}"].astype(np.float32)
        rel, rel_rms = field_change(v_clean, v)
        pert = None if ctx == "clean" else data[f"cloud/{ctx}"]
        pc_pert = None if pert is None else (pert - mu) @ basis.T
        for c, k in enumerate(cols):
            ax = axes[r, c]
            U, V = (v[k] @ u1).reshape(nb, na), (v[k] @ u2).reshape(nb, na)
            if ctx == "clean":
                speed = np.linalg.norm(v[k], axis=-1).reshape(nb, na)
                ax.pcolormesh(A, B, np.log10(speed + 1e-6), cmap="Greys", shading="auto", alpha=0.5, rasterized=True)
            else:
                ax.pcolormesh(A, B, rel[k].reshape(nb, na), cmap="Reds", shading="auto", vmin=0, vmax=2.0,
                              alpha=0.9, rasterized=True)
            ax.streamplot(A[0], B[:, 0], -U, -V, color="#222", density=1.0, linewidth=0.35, arrowsize=0.45)
            ax.scatter(pc_clean[:, 0], pc_clean[:, 1], s=1.2, color=CLEAN_DOT, alpha=0.6, label="clean actions", lw=0)
            if pert is not None:
                ax.scatter(pc_pert[:, 0], pc_pert[:, 1], s=1.2, color=PERTURBED_DOT, alpha=0.6,
                           label="perturbed actions", lw=0)
            ax.set_xlim(lo[0], hi[0])
            ax.set_ylim(lo[1], hi[1])
            ax.set_aspect("equal")
            ax.tick_params(labelsize=5.5, colors=MUTED, length=2, pad=1)
            if c == 0:
                ax.set_ylabel("PC2 (action units)", fontsize=6, color=MUTED, labelpad=1)
            else:
                ax.set_yticklabels([])
            if r == len(ROWS) - 1:
                ax.set_xlabel("PC1 (action units)", fontsize=6, color=MUTED, labelpad=1)
            else:
                ax.set_xticklabels([])
            if r == 0:
                note = "  (noise)" if k == 0 else ("  (last step)" if k == K - 1 else "")
                ax.set_title(f"$t_k = {k / K:.1f}$" + note, fontsize=6.5, pad=2)
            if c == 0:
                text = label
                if pert is not None:
                    shift = float(np.linalg.norm((pert - clean).mean(0)))
                    text += (f"\nfield change {rel_rms.max() * 100:.0f}% of |v| at most"
                             f"\ncenter moved {shift:.2f} ({shift / R:.2f} cloud radii)")
                ax.text(0.03, 0.97, text, transform=ax.transAxes, va="top", ha="left", fontsize=5.3,
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#c3c2b7", alpha=0.9, lw=0.5))
            if r == 1 and c == 0:
                ax.legend(fontsize=5.5, loc="lower left", markerscale=2.5, handletextpad=0.2, borderpad=0.3)
    cb = fig.colorbar(axes[1, 2].collections[0], cax=fig.add_axes([0.915, 0.40, 0.015, 0.22]), extend="max")
    cb.set_label("|v' - v| / |v|", fontsize=6)
    cb.ax.tick_params(labelsize=5.5)
    save(fig, out, "flow_fields")
