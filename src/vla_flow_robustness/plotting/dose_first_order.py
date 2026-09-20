"""Measured W2 against the first-order term of the bound, per perturbation family, with the nonlinear residual dropped.

Row 1 is the theorem's term (E||Pi sum_l T_{N,l+1} J^c_l Delta c||^2)^(1/2) at the clean point; rows 2 and 3 are
diagnostic ablations that take the exact context forcing phi_k, with the clean (row 2) or perturbed (row 3) state
Jacobian (frame_analysis/flow_steps).
"""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .style import FAINT, FAMILY_COLOR, GRID, INK, MUTED, TEXTW, save, use_style

PANELS = {                # family: (x label, ticks)
    "brightness": ("brightness factor", (1.05, 1.4, 1.8, 2.2, 2.5)),
    "noise": ("pixel-noise std", (0.01, 0.05, 0.2, 0.6)),
    "wrist_yaw": ("wrist yaw (degrees)", (0.05, 0.2, 1.0, 5.0, 20.0)),
    "patch_worst": (r"worst patch $\|\Delta o\|$", (0.01, 0.1, 1.0, 10.0)),
    "patch_random": (r"random patch $\|\Delta o\|$", (0.01, 0.1, 1.0, 10.0)),
}
ROW_STYLE = {"1": dict(lw=1.7),
             "2": dict(lw=1.0, ls=(0, (3, 1.6)), marker="^", ms=2.6, mfc="white", mew=0.7),
             "3": dict(lw=1.0, ls=(0, (1, 1.2)), marker="s", ms=2.3, mfc="white", mew=0.7)}
ROW_LABEL = {"1": r"$(\mathbb{E}\|\Pi\,\Sigma_\ell T_{N,\ell+1}J^c_\ell\Delta c\|^2)^{1/2}$ (theorem)",
             "2": r"exact forcing $\phi_k$, clean $J^z_k$",
             "3": r"exact forcing $\phi_k$, perturbed $J^{z\prime}_k$"}
R_STYLE = dict(color=FAINT, lw=1.0, ls=(0, (1, 1.2)))


def level(c):
    """The family's own dose: brightness factor 1 + theta, noise std, yaw degrees; ||Delta o|| for patch directions."""
    if c["family"].startswith("patch"):
        return c["du_norm"]
    return 1 + c["theta"] if c["family"] == "brightness" else c["theta"]


def plot(summary, R, out):
    use_style(7.5, 0.7)
    families = [f for f in PANELS if any(c["family"] == f for c in summary.values())]
    ys = [v for c in summary.values() for v in (c["w2"], *(r["endpoint"]["first_order"] for r in c["rows"].values()))]
    fig, axs = plt.subplots(2, 3, figsize=(TEXTW, 3.5), sharey=True, gridspec_kw=dict(wspace=0.16, hspace=0.5))
    for ax, f in zip(axs.flat, families, strict=False):
        cs = sorted((c for c in summary.values() if c["family"] == f), key=level)
        x = [level(c) for c in cs]
        ax.axhline(R, **R_STYLE)
        for r, style in reversed(ROW_STYLE.items()):
            ax.plot(x, [c["rows"][r]["endpoint"]["first_order"] for c in cs], color=FAMILY_COLOR[f], **style)
        ax.plot(x, [c["w2"] for c in cs], "o", color=INK, ms=2.8, zorder=4)
        ax.set_xscale("log")
        ax.set_yscale("log")
        label, ticks = PANELS[f]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks], fontsize=6.5)
        ax.minorticks_off()
        ax.set_xlabel(label, fontsize=7, labelpad=1.5)
        ax.set_ylim(min(ys) / 1.8, max(ys) * 1.8)
        ax.grid(alpha=0.6, color=GRID, lw=0.5)
        ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.5)
    for ax in axs[:, 0]:
        ax.set_ylabel("distance (action units)", fontsize=7)
    for ax in axs.flat[len(families):]:
        ax.axis("off")
    handles = [Line2D([], [], ls="", marker="o", color=INK, ms=2.8),
               *(Line2D([], [], color=MUTED, **style) for style in ROW_STYLE.values()), Line2D([], [], **R_STYLE)]
    labels = [r"measured $W_2(P,Q)$", *ROW_LABEL.values(), r"radius $R$ of $A$ (scale reference)"]
    axs.flat[-1].legend(handles, labels, loc="center", fontsize=6.3, handlelength=2.4, borderaxespad=0)
    save(fig, out, "dose_first_order")
