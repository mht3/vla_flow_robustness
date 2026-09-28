"""Theorem 2 and Corollary 1 against the Monte Carlo Q(A_τ), with the context change on the x axis: the
context-space twin of probability_mass.plot, one panel per image family.

Per panel, at the 30 matched ||Delta c||_F of run_context_shift:

  the Monte Carlo Q-hat(A_τ), the share of perturbed executed chunks inside the clean region (black);
  "Theorem 1 + Theorem 2": Theorem 2 read at Theorem 1's bound with the context change known (dashed orange); a
      diverged envelope is an infinite budget, drawn at 0 with an open triangle; a point Theorem 1 was not run at is
      a gap;
  "Theorem 1 + Corollary 1": Corollary 1 (the probability bound after translation) read at Theorem 1's predicted
      translation m and residual budget b (solid blue): the translation is not charged to the budget and only the
      residual pays Theorem 2's worst case;
  the clean P-hat(A_τ) (a thin faint line, the one series without markers).

Colour follows the CERTIFICATE, the same in every panel (the family is the panel): blue for Corollary 1, orange for
Theorem 2 (the brightness and pixel-noise colours, as the tube estimate and the unrestricted state-direction estimate
are drawn in context_bound's comparison figure). Every data series carries a MARK at each point.

As ||Delta c||_F -> 0 both certificates stop about 2 points under P-hat(A_τ): the margins are read on the region's
rasterised grid less one cell diagonal, which zeroes the ~2% of clean draws within a diagonal of the boundary
(region.kde_margin) -- the discretisation, not the theorem.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .perturbation_scaling import BOUND_STYLE, DIVERGED_STYLE, HALO, HANDLE, KNOWN_STYLE
from .probability_mass import Q_STYLE
from .style import FAINT, FAMILY_COLOR, GRID, INK, MAIN_SCALE, MUTED, PANEL_TITLE, TEXTW, save, use_style

MARK = dict(marker="o", ms=2.0, mew=0)
COR1_COLOR, THM2_COLOR = FAMILY_COLOR["ray_brightness"], FAMILY_COLOR["ray_noise"]
Q_MARK = dict(**MARK, zorder=8)
P_A_LINE = dict(color=FAINT, lw=0.8, zorder=1)
THM1_LABEL = "Theorem 1 + Theorem 2"
COR1_LABEL = "Theorem 1 + Corollary 1"
COR1_STYLE = dict(lw=1.3, zorder=6)
W2_THM2_LABEL = r"Measured $W_2$ + Theorem 2"
W2_COR1_LABEL = r"Measured $W_2$ + Corollary 1"


def plot(rows, region, n, out, name, families=MAIN_SCALE, measured=False, corollary=False):
    """`rows`: one dict per condition with family ("ray_<f>"), dc_fro, Q, thm1_thm2 and thm1_cor1 (None where not
    yet computed) and diverged; `region`: {"coverage", "P_A"}; `n`: the perturbed draws behind each Q-hat, as a
    legend string. `measured` draws the same two certificates at the ground-truth budgets instead (w2_thm2 and
    w2_cor1: the measured W2, and the measured translation with its residual W2), the companion figure.
    `corollary` draws Corollary 1 at Theorem 1's budget (solid blue) against the measured one (grey round dots, the
    ground truth), so the gap between them is what Theorem 1 costs Corollary 1, with Theorem 1 + Theorem 2 (dashed
    orange): the gap between those two is what the translation buys in certified mass."""
    if corollary:
        return plot_corollary(rows, region, n, out, name, families)
    thm2_key, cor_key = ("w2_thm2", "w2_cor1") if measured else ("thm1_thm2", "thm1_cor1")
    use_style(7.5, 0.7)
    fig, axs = plt.subplots(2, 3, figsize=(TEXTW, 3.9), sharey=True, sharex=True,
                            gridspec_kw=dict(wspace=0.1, hspace=0.42))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.95, bottom=0.2)      # no suptitle: the region is in the caption
    diverged_any = False
    for ax, f in zip(axs.flat, families, strict=True):
        rs = sorted((r for r in rows if r["family"] == f), key=lambda r: r["dc_fro"])
        x = np.array([r["dc_fro"] for r in rs])
        ax.axhline(100 * region["P_A"], **P_A_LINE)
        # a level Theorem 1 was not run at (the tube runs a subset of the levels) is left out, the line drawn through
        # the levels it has
        cor = np.array([np.nan if r.get(cor_key) is None else 100 * r[cor_key] for r in rs])
        ok = np.isfinite(cor)
        ax.plot(x[ok], cor[ok], **HALO)
        ax.plot(x[ok], cor[ok], color=COR1_COLOR, **COR1_STYLE, **MARK)
        ys = np.array([np.nan if r.get(thm2_key) is None else 100 * r[thm2_key] for r in rs])
        ok = np.isfinite(ys)
        ax.plot(x[ok], ys[ok], **HALO)
        ax.plot(x[ok], ys[ok], color=THM2_COLOR, **BOUND_STYLE, **MARK)
        dead = x[[bool(r.get("diverged")) and not measured for r in rs]]
        if len(dead):
            diverged_any = True
            ax.plot(dead, np.zeros(len(dead)), color=MUTED, mec=MUTED, **DIVERGED_STYLE)
        ax.plot(x, [100 * r["Q"] for r in rs], **Q_STYLE, **Q_MARK)
        ax.set_xscale("log")
        ax.set_ylim(-3, 103)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlabel(r"$\|\Delta c\|_F$", fontsize=6.8, labelpad=1.5)
        ax.set_title(PANEL_TITLE[f], fontsize=6.4, pad=2.5, color=INK)
        ax.grid(alpha=0.6, color=GRID, lw=0.5)
        ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.3)
    for row in axs:
        row[0].set_ylabel(r"$Q(A_\tau)$ (%)", fontsize=7)
    # ncol=2 fills column by column: [Monte Carlo, clean P-hat] | [Theorem 1 + Corollary 1, Theorem 1 + Theorem 2]
    handles = [Line2D([], [], **Q_STYLE, **Q_MARK), Line2D([], [], **P_A_LINE),
               Line2D([], [], color=COR1_COLOR, **COR1_STYLE, **MARK),
               Line2D([], [], color=THM2_COLOR, **BOUND_STYLE, **MARK)]
    labels = [fr"Monte Carlo $\hat Q(A_\tau)$ ({n} draws)", fr"clean $\hat P(A_\tau) = {100 * region['P_A']:.0f}$%",
              W2_COR1_LABEL if measured else COR1_LABEL, W2_THM2_LABEL if measured else THM1_LABEL]
    if diverged_any:
        handles.append(Line2D([], [], color=MUTED, mec=MUTED, **DIVERGED_STYLE))
        labels.append("Theorem 1 envelope diverged")
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3 if diverged_any else 2,
               fontsize=6.2,
               columnspacing=1.4, handlelength=HANDLE, borderaxespad=0.1)
    save(fig, out, name, tight=False)


def plot_corollary(rows, region, n, out, name, families=MAIN_SCALE):
    use_style(7.5, 0.7)
    fig, axs = plt.subplots(2, 3, figsize=(TEXTW, 3.9), sharey=True, sharex=True,
                            gridspec_kw=dict(wspace=0.1, hspace=0.42))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.95, bottom=0.2)      # no suptitle: the region is in the caption
    for ax, f in zip(axs.flat, families, strict=True):
        rs = sorted((r for r in rows if r["family"] == f), key=lambda r: r["dc_fro"])
        x = np.array([r["dc_fro"] for r in rs])
        ax.axhline(100 * region["P_A"], **P_A_LINE)
        ax.plot(x, [100 * r["w2_cor1"] for r in rs], color=MUTED, **{**KNOWN_STYLE, "zorder": 6.5}, **MARK)
        cor = np.array([np.nan if r.get("thm1_cor1") is None else 100 * r["thm1_cor1"] for r in rs])
        thm2 = np.array([np.nan if r.get("thm1_thm2") is None else 100 * r["thm1_thm2"] for r in rs])
        ok, okc = np.isfinite(thm2), np.isfinite(cor)       # through the levels Theorem 1 was run at
        ax.plot(x[ok], thm2[ok], **HALO)
        ax.plot(x[ok], thm2[ok], color=THM2_COLOR, **BOUND_STYLE, **MARK)
        ax.plot(x[okc], cor[okc], **HALO)
        ax.plot(x[okc], cor[okc], color=COR1_COLOR, **COR1_STYLE, **MARK)
        ax.plot(x, [100 * r["Q"] for r in rs], **Q_STYLE, **Q_MARK)
        ax.set_xscale("log")
        ax.set_ylim(-3, 103)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlabel(r"$\|\Delta c\|_F$", fontsize=6.8, labelpad=1.5)
        ax.set_title(PANEL_TITLE[f], fontsize=6.4, pad=2.5, color=INK)
        ax.grid(alpha=0.6, color=GRID, lw=0.5)
        ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.3)
    for row in axs:
        row[0].set_ylabel(r"$Q(A_\tau)$ (%)", fontsize=7)
    # ncol=3 fills column by column: [Monte Carlo, clean P-hat] | [Theorem 1 + Theorem 2, Theorem 1 + Corollary 1]
    # | [Measured W2 + Corollary 1]
    handles = [Line2D([], [], **Q_STYLE, **Q_MARK), Line2D([], [], **P_A_LINE),
               Line2D([], [], color=THM2_COLOR, **BOUND_STYLE, **MARK),
               Line2D([], [], color=COR1_COLOR, **COR1_STYLE, **MARK), Line2D([], [], color=MUTED, **KNOWN_STYLE, **MARK)]
    labels = [fr"Monte Carlo $\hat Q(A_\tau)$ ({n} draws)", fr"clean $\hat P(A_\tau) = {100 * region['P_A']:.0f}$%",
              THM1_LABEL, COR1_LABEL, W2_COR1_LABEL]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=6.2,
               columnspacing=1.4, handlelength=HANDLE, borderaxespad=0.1)
    save(fig, out, name, tight=False)
