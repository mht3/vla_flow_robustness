"""The Distribution tab's figures, in the paper's style (CPU; every function takes a Measurement, returns a figure).

Clean actions blue, perturbed red; the three distances are "W2", "Paired Pointwise RMS" and "Baseline"; distances are
in action units of the executed chunk Pi (10 steps x 7 coordinates); streamlines show the motion -v; the red shade is
|v' - v| / |v| on the executed coordinates. Functions are in the order the tab shows them.
"""

from __future__ import annotations

from io import BytesIO

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ...plotting.style import CLEAN_DOT, FAINT, GRID, INK, MUTED, PERTURBED_DOT  # noqa: E402
from ...robustness_bound.geometry import field_change, pca_axes, radius  # noqa: E402
from ...robustness_bound.transport import transport, w2  # noqa: E402

STYLE = {
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": FAINT, "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5, "savefig.facecolor": "white",
}


def png(fig, dpi: int = 130) -> bytes:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def summary(m) -> dict:
    """Every number the panels print."""
    s = transport(m.a, m.a_prime)
    mu, axes, variance = pca_axes(m.a, 3)
    s.update(n=len(m.a), dims=m.a.shape[1], R=radius(m.a), mu=mu, axes=axes, variance=variance[:3],
             baseline=None if m.a_baseline is None else w2(m.a, m.a_baseline),
             max_move=float(np.linalg.norm(m.a_prime - m.a, axis=1).max()))
    return s


def _to_rgb(img: np.ndarray) -> np.ndarray:
    """SigLIP ``[3, H, W]`` in [-1, 1] -> ``[H, W, 3]`` in [0, 1], with the policy tensor's mirror undone."""
    return np.clip((np.transpose(img, (1, 2, 0)) + 1.0) / 2.0, 0, 1)[:, ::-1]


def _square_limits(points: np.ndarray, pad: float = 0.3, tail: float = 2.5):
    """Square limits over the central (100 - 2 tail) % of ``points`` [n, 2], so one far draw cannot shrink the cloud
    to a corner. Returns the limits and how many points fall outside them."""
    lo, hi = np.percentile(points, [tail, 100 - tail], axis=0)
    centre = (lo + hi) / 2
    half = (1 + pad) * max(np.max(hi - lo) / 2, 1e-9)
    inside = np.all(np.abs(points - centre) <= half, axis=1)
    return (centre - half, centre + half), int(np.sum(~inside))


def _mark_outside(ax, n: int) -> None:
    if n:
        ax.text(0.98, 0.02, f"{n} draw{'s' if n > 1 else ''} outside view", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=7, color=MUTED)


def inputs_figure(m, amplify: float = 4.0):
    """1. The clean and perturbed camera inputs and their difference."""
    clean, perturbed = m.images["clean"], m.images["perturbed"]
    names = ["agentview", "wrist camera"]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(clean), 3, figsize=(7.6, 2.55 * len(clean)), layout="constrained",
                                 squeeze=False)
        for i in range(len(clean)):
            x, y = _to_rgb(clean[i]), _to_rgb(perturbed[i])
            panels = ((x, "clean"), (y, "perturbed"), (np.clip(np.abs(y - x) * amplify, 0, 1),
                                                         f"|difference| x{amplify:g}"))
            for j, (img, title) in enumerate(panels):
                ax = axes[i, j]
                ax.imshow(img)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
                if i == 0:
                    ax.set_title(title)
                if j == 0:
                    ax.set_ylabel(names[i] if i < len(names) else f"camera {i}")
        fig.suptitle(f"Input perturbation: ||o' - o|| = {m.image_change:.1f} in normalized pixel units, "
                     "all cameras", fontsize=9.5)
    return fig


def pca_figure(m, s: dict):
    """2. Both endpoint clouds on the clean cloud's PC1-PC3, unwhitened, square panels with equal scales."""
    x = (m.a - s["mu"]) @ s["axes"].T
    y = (m.a_prime - s["mu"]) @ s["axes"].T
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.7), layout="constrained")
        for ax, (i, j) in zip(axes, [(0, 1), (0, 2), (1, 2)], strict=True):
            (lo, hi), outside = _square_limits(np.concatenate([x[:, [i, j]], y[:, [i, j]]]))
            ax.scatter(x[:, i], x[:, j], s=9, color=CLEAN_DOT, alpha=0.6, lw=0, label="clean actions")
            ax.scatter(y[:, i], y[:, j], s=9, color=PERTURBED_DOT, alpha=0.6, lw=0, label="perturbed actions")
            ax.set_xlim(lo[0], hi[0])
            ax.set_ylim(lo[1], hi[1])
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel(f"PC{i + 1} ({s['variance'][i]:.0%} of clean variance), action units")
            ax.set_ylabel(f"PC{j + 1} ({s['variance'][j]:.0%}), action units")
            _mark_outside(ax, outside)
        axes[0].legend(frameon=True, loc="upper left", markerscale=2, fontsize=7.5)
        fig.suptitle(f"Clean and perturbed action clouds on the clean cloud's first three principal axes "
                     f"({s['n']} shared noise draws, executed chunk)", fontsize=9.5)
    return fig


def residual_figure(m, s: dict, max_arrows: int = 70):
    """3. Each draw's displacement a' - a minus the mean displacement, on PC1 x PC2 in clean-cloud sd."""
    axes2 = s["axes"][:2]
    sd = ((m.a - s["mu"]) @ axes2.T).std(0) + 1e-12
    pc = ((m.a - s["mu"]) @ axes2.T) / sd
    left = (m.a_prime - m.a) - (m.a_prime - m.a).mean(0)
    arrows = (left @ axes2.T) / sd
    left_median = float(np.median(np.linalg.norm(left, axis=1)))
    in_plane = float(np.sum((left @ axes2.T) ** 2) / max(np.sum(left**2), 1e-30))
    (lo, hi), outside = _square_limits(pc)
    typical = max(np.percentile(np.linalg.norm(arrows, axis=1), 90), 1e-9)
    amp = max(1.0, round(0.12 * (hi[0] - lo[0]) / typical))
    idx = np.linspace(0, len(pc) - 1, min(max_arrows, len(pc)), dtype=int)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(10.2, 4.4), layout="constrained")
        ax.scatter(pc[:, 0], pc[:, 1], s=9, color=CLEAN_DOT, alpha=0.55, lw=0, label="clean actions")
        ax.quiver(pc[idx, 0], pc[idx, 1], amp * arrows[idx, 0], amp * arrows[idx, 1], angles="xy", scale_units="xy",
                  scale=1, width=0.0025, color=PERTURBED_DOT, label="displacement minus the average")
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("PC1 (clean cloud sd)")
        ax.set_ylabel("PC2 (clean cloud sd)")
        ax.legend(frameon=True, loc="upper left", fontsize=7.5)
        _mark_outside(ax, outside)
        ax.set_title(f"Arrows x{amp:g}: left over {left_median:.3f} action units per draw (median), "
                     f"{in_plane:.0%} of it in this plane", fontsize=9)
    return fig


def distance_figure(m, s: dict):
    """4. Paired Pointwise RMS, W2 and Baseline against the clean cloud radius R."""
    rows = [("Paired Pointwise RMS", s["C"]), ("W2", s["W2"])]
    if s["baseline"] is not None:
        rows.append(("Baseline", s["baseline"]))
    ys = np.arange(len(rows))[::-1]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8.0, 2.7), layout="constrained")
        for yv, (name, val) in zip(ys, rows, strict=True):
            if name == "W2":
                ax.plot([val], [yv], "o", color=INK, ms=7, zorder=3)
            elif name == "Baseline":
                ax.plot([1e-4, val], [yv, yv], ":", color=FAINT, lw=2)
                ax.plot([val], [yv], "|", color=FAINT, ms=14, mew=2)
            else:
                ax.barh([yv], [val], color=PERTURBED_DOT, height=0.5, alpha=0.9)
            ax.text(val * 1.08, yv, f"{val:.3f}", va="center", fontsize=8.5, color=MUTED)
        ax.axvline(s["R"], color=MUTED, ls="-.", lw=1)
        ax.text(s["R"], -0.45, "  clean cloud radius", fontsize=7.5, color=MUTED, va="bottom")
        vals = [v for _, v in rows if v > 0] + [s["R"]]
        ax.set_xscale("log")
        ax.set_xlim(min(vals) / 3, max(vals) * 3)
        ax.set_yticks(ys, [r[0] for r in rows])
        ax.set_xlabel("distance between clean and perturbed action clouds (action units)")
        ax.set_title(f"{s['n']} shared draws, executed chunk ({s['dims']} coordinates)")
        ax.grid(axis="y", visible=False)
    return fig


def field_figure(m, s: dict, vmax: float = 2.0):
    """5. The clean and perturbed velocity fields on the clean executed chunk's PC1 x PC2 plane (Figure 1)."""
    p = m.plane
    a_axis, b_axis, u = p["a_axis"], p["b_axis"], p["axes"]
    shape = (len(b_axis), len(a_axis))
    A, B = np.meshgrid(a_axis, b_axis, indexing="xy")
    n = u.shape[1]
    pc, pc_prime = (m.a - p["mu"]) @ u.T, (m.a_prime - p["mu"]) @ u.T
    rel, rel_rms = field_change(p["v"], p["v_prime"], n)
    lo, hi = np.array([a_axis[0], b_axis[0]]), np.array([a_axis[-1], b_axis[-1]])
    w, h = hi - lo
    ncol = len(p["steps"])
    panel_w = 3.3
    panel_h = float(np.clip(panel_w * h / w, 1.6, 5.0))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, ncol, figsize=(panel_w * ncol + 1.0, 2 * panel_h + 1.1), layout="constrained",
                                 squeeze=False)
        for c, k in enumerate(p["steps"]):
            for r, v in enumerate((p["v"][c], p["v_prime"][c])):
                ax = axes[r, c]
                if r == 0:
                    speed = np.linalg.norm(v, axis=-1).reshape(shape)
                    ax.pcolormesh(A, B, np.log10(speed + 1e-6), cmap="Greys", shading="auto", alpha=0.5)
                else:
                    mesh = ax.pcolormesh(A, B, rel[c].reshape(shape), cmap="Reds", shading="auto", vmin=0,
                                         vmax=vmax, alpha=0.9)
                in_plane = v[:, :n] @ u.T
                ax.streamplot(a_axis, b_axis, -in_plane[:, 0].reshape(shape), -in_plane[:, 1].reshape(shape),
                              color=INK, density=0.9, linewidth=0.6, arrowsize=0.8)
                ax.scatter(pc[:, 0], pc[:, 1], s=5, color=CLEAN_DOT, alpha=0.6, lw=0, label="clean actions")
                if r == 1:
                    ax.scatter(pc_prime[:, 0], pc_prime[:, 1], s=5, color=PERTURBED_DOT, alpha=0.6, lw=0,
                               label="perturbed actions")
                ax.set_xlim(lo[0], hi[0])
                ax.set_ylim(lo[1], hi[1])
                ax.set_aspect("equal")
                ax.grid(False)
                note = "  (noise)" if k == 0 else ("  (last step)" if k == p["N"] - 1 else "")
                ax.set_title(f"$t_k = {k / p['N']:.1f}${note}")
                if c == 0:
                    ax.set_ylabel("PC2 (action units)")
                if r == 1:
                    ax.set_xlabel("PC1 (action units)")
        box = dict(boxstyle="round,pad=0.3", fc="white", ec=GRID, alpha=0.9)
        axes[0, 0].text(0.03, 0.97, "clean image (reference)", transform=axes[0, 0].transAxes, va="top",
                        fontsize=8, bbox=box)
        shift = s["mean"]
        axes[1, 0].text(
            0.03, 0.97,
            f"{m.label or 'perturbed image'}\nfield change {rel_rms.max() * 100:.0f} % of |v| at most (RMS over "
            f"the plane)\ncloud centre moved {shift:.2f} action units ({shift / s['R']:.2f} cloud radii)\n"
            f"Paired Pointwise RMS {s['C']:.2f}, W2 {s['W2']:.2f}  ({s['n']} draws)",
            transform=axes[1, 0].transAxes, va="top", fontsize=7.5, bbox=box)
        axes[1, -1].legend(fontsize=7, loc="lower right", markerscale=2)
        fig.colorbar(mesh, ax=axes[1, :], shrink=0.8, label="|v' - v| / |v|", extend="max")
        fig.suptitle("The velocity field on the clean executed chunk's PC1 x PC2 plane (streamlines: where the flow "
                     "moves; red shade: how much the perturbed image changed the field)", fontsize=9.5)
    return fig
