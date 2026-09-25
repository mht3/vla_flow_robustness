"""The clean action region against the perturbed distribution: what Theorem 2 is measuring, drawn.

One panel per size of the same perturbation, on the leading two principal components of the clean executed chunk
(action units). Each panel holds the same three things:

  the boundary of A_τ, the clean distribution's 95% highest-density region (Section 3.4);
  the clean executed chunks P, in blue, the sample P-hat(A_τ) and the margins of Theorem 2 are measured on;
  the perturbed executed chunks Q, in orange, on the SAME flow noise, so a point and its clean partner differ only
  by the perturbation.

Q(A_τ) is the share of orange inside the region, which is what probability_mass.py plots against ||Delta o||; this
figure is the same quantity at three sizes, in the space the actions live in. The panels share one frame and one
pair of limits, so the shift between them is comparable by eye.

The curve is the boundary of the region's SHADOW on the plane (f minimized over the component not drawn, at the
same level c) -- a point of A_τ always lies inside it, but membership is decided in all three components, so a
point drawn inside the curve can still be outside the set. The curve is the aid; the Q-hat in each panel title is
the measurement.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .style import BLUE, GRID, INK, MUTED, ORANGE, TEXTW, save, use_style

CLEAN, PERTURBED = BLUE, ORANGE          # two categorical hues: CVD dE 24.7, normal-vision dE 33.6, both >= 3:1
DOT = dict(s=2.4, lw=0, rasterized=True)


def rows_of(mass, coverage, ids):
    """The probability_mass rows of `ids`, in that order: ||Delta o||, the measured Q(A_τ) and Theorem 2 at W2."""
    by_id = {r["id"]: r for r in mass["regions"][f"{float(coverage):g}"]["rows"]}
    return [by_id[i] for i in ids if i in by_id]


def plot(ov, mass, out, name=None, ids=None, certificate=False, title_of=None, clean_label=None,
         perturbed_label=None):
    """`ids` picks which of the collected sizes to draw; `certificate` adds what Theorem 2 returns at the measured
    W2 to each panel title. That is the `_true` variant, and it is drawn at sizes where the theorem still returns
    something -- what the a priori budget does instead is the companion figure's business, not this one's.
    `title_of(row)` replaces the title lines and `clean_label` / `perturbed_label` the clouds' legend entries (the
    context-space variant, make_context_mass)."""
    use_style(7.5, 0.7)
    coverage = float(ov["coverage"])
    ids = [str(i) for i in (ids if ids is not None else ov["ids"]) if f"pts_{i}" in ov]
    rows = rows_of(mass, coverage, ids)
    if not rows:
        return
    a, b = (int(v) for v in ov["pair"])
    clean = ov["clean"]
    clouds = [ov[f"pts_{r['id']}"] for r in rows]
    everything = np.vstack([clean, *clouds])
    # Limits from the data's own extent rather than a symmetric range: the shift is one-sided, and a symmetric box
    # spends half the height on empty space the equal aspect then charges the panels for.
    span = [(everything[:, i].min(), everything[:, i].max()) for i in (a, b)]
    lim = [(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo)) for lo, hi in span]

    titles = []
    for r in rows:
        title = [fr"$\|\Delta o\|_2 = {r['du_norm']:.4g}$", fr"$\hat Q(A_\tau) = {100 * r['Q']:.1f}\%$"]
        if title_of is not None:
            title = title_of(r)
        elif certificate:
            # A vacuous certificate is written as such: ">= 0%" reads as a result and this is the absence of one.
            title.append(fr"Theorem 2 $\geq {100 * r['bound_at_w2']:.0f}\%$" if r["bound_at_w2"] > 0
                         else r"Theorem 2: vacuous")
        titles.append(title)
    extra = 0.14 * max(0, max(len(t) for t in titles) - 3)          # height for title lines past the third
    height = 2.45 + extra
    fig, axs = plt.subplots(1, len(rows), figsize=(TEXTW, height), squeeze=False,
                            gridspec_kw=dict(wspace=0.30))
    fig.subplots_adjust(left=0.085, right=0.995, top=1 - (0.49 + extra) / height, bottom=0.42875 / height)
    for ax, q, title in zip(axs[0], clouds, titles, strict=True):
        ax.scatter(q[:, a], q[:, b], color=PERTURBED, alpha=0.5, zorder=2, **DOT)
        ax.scatter(clean[:, a], clean[:, b], color=CLEAN, alpha=0.5, zorder=3, **DOT)
        ax.contour(ov["axis_0"], ov["axis_1"], ov["outline"].T,           # the region, on top of both clouds
                   levels=[float(ov["c"])], colors=[INK], linewidths=1.1, zorder=4,
                   linestyles="solid")     # contour dashes NEGATIVE levels, and -log p is negative wherever p > 1
        ax.set_title("\n".join(title), fontsize=6.4 if len(title) <= 3 else 6.0, pad=3.5, color=INK, linespacing=1.5)
        ax.set_xlabel(f"PC{a + 1} (action units)", fontsize=6.8, labelpad=1.5)
        ax.set_xlim(*lim[0])
        ax.set_ylim(*lim[1])
        ax.set_aspect("equal", adjustable="box")            # the same action units on both axes
        for axis, (lo, hi) in zip((ax.xaxis, ax.yaxis), lim, strict=True):
            axis.set_ticks([t for t in (-0.5, 0.0, 0.5) if lo < t < hi])
        ax.grid(alpha=0.6, color=GRID, lw=0.5)
        ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.0, colors=MUTED)
    axs[0][0].set_ylabel(f"PC{b + 1}", fontsize=6.8, labelpad=1.0)

    handles = [Line2D([], [], ls="", marker="o", ms=3.0, mew=0, color=CLEAN),
               Line2D([], [], ls="", marker="o", ms=3.0, mew=0, color=PERTURBED),
               Line2D([], [], color=INK, lw=1.1)]
    labels = [clean_label or fr"clean $P$ ({len(clean)} draws)", perturbed_label or r"perturbed $Q$, same noise",
              # "Projection", not "A_τ": membership is decided in all three components and this curve is the
              # 2-D projection of that set, which every member lies inside but non-members can too.
              r"Projection of $P(A_\tau)$ log density level set"]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0441 / height), ncol=3,
               fontsize=6.2, columnspacing=1.5, handlelength=1.8, borderaxespad=0.1, labelcolor=INK)
    # Which budget the theorem is read at. The a priori B is vacuous at every size drawn, so saying only
    # "Theorem 2" would credit the certificate with a number the a priori bound does not deliver.
    save(fig, out, name or ("region_overlap_true" if certificate else "region_overlap"), tight=False)
