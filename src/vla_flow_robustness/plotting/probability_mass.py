"""Q(A), the share of perturbed executed chunks inside the clean region A, against each family's dose: the Monte Carlo
estimate, its Clopper-Pearson lower bound, the Wasserstein-Markov lower bound (eq. 44) with the row-1 B, and the
first-order predictions of eqs. 44 and 47 (residual dropped: B-hat = first-order term, b_N = 0)."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .dose_first_order import PANELS, level
from .style import BLUE, FAINT, GRID, INK, ORANGE, TEXTW, save, use_style

STYLES = {
    "Q": dict(color=INK, lw=1.5, marker="o", ms=2.6),
    "Q_cp": dict(color=INK, lw=0.9, ls=(0, (3, 1.5))),
    "wasserstein": dict(color=ORANGE, lw=1.2, marker="D", ms=2.3),
    "wasserstein_first_order": dict(color=ORANGE, lw=1.0, ls=(0, (3, 1.5)), marker="D", ms=2.3, mfc="white", mew=0.7),
    "envelope_first_order": dict(color=BLUE, lw=1.0, ls=(0, (3, 1.5)), marker="s", ms=2.5, mfc="white", mew=0.7),
}
P_A_STYLE = dict(color=FAINT, lw=1.0, ls=(0, (1, 1.2)))


def plot(mass, out):
    use_style(7.5, 0.7)
    families = [f for f in PANELS if any(r["family"] == f for r in mass["rows"])]
    fig, axs = plt.subplots(2, 3, figsize=(TEXTW, 3.4), sharey=True, gridspec_kw=dict(wspace=0.16, hspace=0.5))
    for ax, f in zip(axs.flat, families, strict=False):
        rs = sorted((r for r in mass["rows"] if r["family"] == f), key=level)
        x = [level(r) for r in rs]
        ax.axhline(100 * mass["P_A"], **P_A_STYLE)
        for key, style in STYLES.items():
            ax.plot(x, [100 * r[key] for r in rs], **style)
        ax.set_xscale("log")
        label, ticks = PANELS[f]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks], fontsize=6.5)
        ax.minorticks_off()
        ax.set_xlabel(label, fontsize=7, labelpad=1.5)
        ax.set_ylim(-3, 103)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(alpha=0.6, color=GRID, lw=0.5)
        ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.5)
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$Q(A)$, % of chunks in $A$", fontsize=7)
    for ax in axs.flat[len(families):]:
        ax.axis("off")
    handles = [Line2D([], [], **style) for style in STYLES.values()] + [Line2D([], [], **P_A_STYLE)]
    labels = [f"Monte Carlo $Q(A)$ ({mass['n']} draws)",
              f"Clopper$-$Pearson {100 * (1 - mass['alpha']):g}% lower",
              r"eq. (44), $B$ = first order + residual",
              r"eq. (44), $\hat B$ = first order",
              r"eq. (47), first order, $b_N=0$",
              r"clean $P(A)$"]
    axs.flat[-1].legend(handles, labels, loc="center left", bbox_to_anchor=(0.0, 0.5), fontsize=6.0,
                        handlelength=2.0, borderaxespad=0)
    save(fig, out, "probability_mass")
