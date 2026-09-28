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
from matplotlib.legend_handler import HandlerPatch
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch
from matplotlib.ticker import MaxNLocator

from .style import BLUE, GRID, INK, MAIN_SCALE, MUTED, ORANGE, PANEL_TITLE, TEXTW, save, use_style

CLEAN, PERTURBED = BLUE, ORANGE          # two categorical hues: CVD dE 24.7, normal-vision dE 33.6, both >= 3:1
DOT = dict(s=2.4, lw=0, rasterized=True)
SHIFT_ARROW = dict(arrowstyle="-|>", mutation_scale=7, color=INK, lw=1.0, shrinkA=0, shrinkB=0, zorder=5)


class ArrowHandle(HandlerPatch):
    """A legend entry drawn as the arrow itself."""

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        return [FancyArrowPatch((-xdescent, height / 2 - ydescent), (width - xdescent, height / 2 - ydescent),
                                transform=trans, **SHIFT_ARROW)]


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


def plot_families(clean, clouds, rows, shadow, out, name, families=MAIN_SCALE, n_total=None, pcs=5, layout=(2, 3),
                  title_of=None, shifts=None, perturbed_label=None):
    """At one matched ||Delta c||_F, every image family's perturbed cloud against the clean one on the first two
    principal components, over the shadow of A_tau on that plane, filled with the density's shading (the region is a
    kernel density on the leading `pcs` components, so the filled area is the 2-D projection of the set: every member
    lies inside it). `clean` [n, >=2]
    and `clouds` {family: [n, >=2]} are in the region's components; `rows` {family: make_context_mass row} give the
    title: ||Delta c||_F, the Monte Carlo Q-hat(A_tau) and Theorem 1 + Corollary 1, floored to a whole percent (a
    lower bound rounded up would claim more than it certifies). `shadow` = (axis_0, axis_1, values [len0, len1], c).

    The panels need not be families: `families` are the keys of `clouds` and `rows` in panel order, `layout` the
    grid, `title_of(key, row)` replaces a panel's title lines and `perturbed_label` the perturbed cloud's legend entry.
    `shifts` {key: (x, y, dx, dy)} draws an arrow per panel on the plane, for Theorem 1's predicted translation m of
    Corollary 1 from the clean mean (run_object_patch's make_object_patch_overlap)."""
    use_style(7.5, 0.7)
    axis_0, axis_1, values, c = shadow
    everything = np.vstack([clean[:, :2], *(clouds[f][:, :2] for f in families)])
    X, Y = np.meshgrid(axis_0, axis_1, indexing="ij")
    member = values <= c                                     # the limits hold the clouds and the whole shadow
    span = [(min(everything[:, i].min(), g[member].min()), max(everything[:, i].max(), g[member].max()))
            for i, g in ((0, X), (1, Y))]
    lim = [(lo - 0.04 * (hi - lo), hi + 0.04 * (hi - lo)) for lo, hi in span]
    # A_tau's shadow filled with the density's own shading and nothing outside it: a light grey ramp (one neutral hue,
    # so the two clouds keep their colours), darker where the profile density is higher (lower min f)
    levels = np.linspace(float(values.min()), float(c), 7)
    shades = [plt.cm.Greys(v) for v in np.linspace(0.32, 0.06, len(levels) - 1)]
    legend_rows = 1 if shifts is None else 2
    height = 4.5 if layout[0] == 2 else 2.3 + 0.13 * (legend_rows - 1)
    fig, axs = plt.subplots(*layout, figsize=(TEXTW, height), sharex=True, sharey=True, squeeze=False,
                            gridspec_kw=dict(wspace=0.10, hspace=0.45))
    fig.subplots_adjust(left=0.08, right=0.995, top=1 - 0.5625 / height,
                        bottom=(0.585 if layout[0] == 2 else 0.43 + 0.13 * (legend_rows - 1)) / height)
    for ax, f in zip(axs.flat, families, strict=True):
        q, r = clouds[f], rows[f]
        ax.scatter(q[:, 0], q[:, 1], color=PERTURBED, alpha=0.5, zorder=2, **DOT)
        ax.scatter(clean[:, 0], clean[:, 1], color=CLEAN, alpha=0.5, zorder=3, **DOT)
        ax.contourf(axis_0, axis_1, values.T, levels=levels, colors=shades, zorder=1)   # A_tau only, denser darker
        if shifts is not None:
            x, y, dx, dy = shifts[f]
            ax.add_patch(FancyArrowPatch((x, y), (x + dx, y + dy), **SHIFT_ARROW))
        cert = r.get("thm1_cor1")
        title = title_of(f, r) if title_of is not None else [
            PANEL_TITLE[f], fr"$\|\Delta c\|_F = {r['dc_fro']:.3g}$", fr"$\hat Q(A_\tau) = {100 * r['Q']:.1f}\%$",
            "Theorem 1 + Corollary 1: not computed" if cert is None
            else fr"Theorem 1 + Corollary 1 $\geq {np.floor(100 * cert):.0f}\%$"]
        ax.set_title("\n".join(title), fontsize=6.2, pad=3.0, color=INK, linespacing=1.45)
        ax.set_xlim(*lim[0])
        ax.set_ylim(*lim[1])
        ax.set_aspect("equal", adjustable="box")            # the same action units on both axes
        ax.grid(alpha=0.6, color=GRID, lw=0.5)
        ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.0, colors=MUTED)
    for ax in axs[-1]:
        ax.set_xlabel("PC1 (action units)", fontsize=6.8, labelpad=1.5)
    for row in axs:
        row[0].set_ylabel("PC2", fontsize=6.8, labelpad=1.0)
    shown = len(clean)
    handles = [Line2D([], [], ls="", marker="o", ms=3.0, mew=0, color=CLEAN),
               Line2D([], [], ls="", marker="o", ms=3.0, mew=0, color=PERTURBED),
               Patch(facecolor=plt.cm.Greys(0.20), edgecolor="none")]
    labels = [fr"clean $P$ ({shown} of {n_total} shown)" if n_total and n_total > shown else r"clean $P$",
              perturbed_label or r"perturbed $Q$, same noise",
              fr"$A_\tau$ (95%, {pcs} PCs) on PC1, PC2; darker = denser"]
    handler_map = None
    if shifts is not None:
        handles.append(FancyArrowPatch((0, 0), (1, 0), **SHIFT_ARROW))
        labels.append(r"Theorem 1's predicted translation $m$ (Corollary 1), from the clean mean")
        handler_map = {FancyArrowPatch: ArrowHandle()}
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3 if shifts is None else 2,
               fontsize=6.2, columnspacing=1.5, handlelength=1.8, borderaxespad=0.1, labelcolor=INK,
               handler_map=handler_map)
    save(fig, out, name, tight=False)


def plot_pairs(images, clean, cloud, shadows, out, name, image_titles, n_total=None, pcs=5):
    """One perturbation in images and in actions, one row: the clean and the perturbed camera image, then the clean
    and perturbed executed-chunk clouds on each pair of principal components in `shadows` {(i, j): (axis_i, axis_j,
    values [len_i, len_j], c)}, over that pair's shadow of A_tau filled with the density's shading as in
    plot_families. `clean`, `cloud` [n, >=3] are in the region's components (the same flow noise row by row). The
    cloud panels share one square window in action units, so they are the same size and their spreads compare."""
    use_style(7.5, 0.7)
    pairs = list(shadows)
    dims = sorted({d for pair in pairs for d in pair})
    pts = np.vstack([clean[:, dims], cloud[:, dims]])
    lo, hi = float(pts.min()), float(pts.max())
    pad = 0.06 * (hi - lo)
    window = (lo - pad, hi + pad)
    cols = 2 + len(pairs)
    fig, axs = plt.subplots(1, cols, figsize=(TEXTW, 1.72), gridspec_kw=dict(wspace=0.42))
    fig.subplots_adjust(left=0.01, right=0.995, top=0.82, bottom=0.28)
    for ax, img, title in zip(axs[:2], images, image_titles, strict=True):
        ax.imshow(img, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.4)
            spine.set_color("#cccccc")
        ax.set_title(title, fontsize=6.4, pad=3, color=INK, linespacing=1.3)
    for ax, (i, j) in zip(axs[2:], pairs, strict=True):
        axis_0, axis_1, values, c = shadows[(i, j)]
        levels = np.linspace(float(values.min()), float(c), 7)
        shades = [plt.cm.Greys(v) for v in np.linspace(0.32, 0.06, len(levels) - 1)]
        ax.contourf(axis_0, axis_1, values.T, levels=levels, colors=shades, zorder=1)
        ax.scatter(cloud[:, i], cloud[:, j], color=PERTURBED, alpha=0.5, zorder=2, **DOT)
        ax.scatter(clean[:, i], clean[:, j], color=CLEAN, alpha=0.5, zorder=3, **DOT)
        ax.set_xlim(*window)
        ax.set_ylim(*window)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(f"PC{i + 1}", fontsize=6.2, labelpad=1.0)
        ax.set_ylabel(f"PC{j + 1}", fontsize=6.2, labelpad=0.5)
        ax.grid(alpha=0.6, color=GRID, lw=0.5)
        ax.tick_params(length=2, width=0.5, pad=1.2, labelsize=5.2, colors=MUTED)
    shown = len(clean)
    handles = [Line2D([], [], ls="", marker="o", ms=3.0, mew=0, color=CLEAN),
               Line2D([], [], ls="", marker="o", ms=3.0, mew=0, color=PERTURBED),
               Patch(facecolor=plt.cm.Greys(0.20), edgecolor="none")]
    labels = [fr"clean $P$ ({shown} of {n_total} shown)" if n_total and n_total > shown else r"clean $P$",
              r"perturbed $Q$, same noise", fr"$A_\tau$ (95%, {pcs} PCs), projected; darker = denser"]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=6.0,
               columnspacing=1.4, handlelength=1.6, borderaxespad=0.1, labelcolor=INK)
    save(fig, out, name, tight=False)


def plot_shift_rows(rows, shadows, out, name):
    """Perturbations of one task, a row each: the image difference o' - o (mid-grey is no change, stretched to the
    row's largest |change|), then the clean and perturbed executed-chunk clouds on each pair of principal components
    over A_tau's shadow on that pair, all cloud panels on one square window (the clouds and the whole shadow) with the
    same ticks on both axes, in action units. `rows` [{"label", "summary", "diff" [H, W, 3] in [-1, 1], "clean",
    "cloud" [n, >=3]}], `shadows` {(i, j): (axis_i, axis_j, values, c)} shared by the rows (one task, one region)."""
    use_style(7.5, 0.7)
    plt.rcParams["savefig.dpi"] = 600                  # the rasterized dots print as dots, not 100 dpi blocks
    pairs = list(shadows)
    dims = sorted({d for pair in pairs for d in pair})
    pts = [np.vstack([r["clean"][:, dims], r["cloud"][:, dims]]).ravel() for r in rows]
    for axis_0, axis_1, values, c in shadows.values():
        X, Y = np.meshgrid(axis_0, axis_1, indexing="ij")
        pts += [X[values <= c], Y[values <= c]]
    lo, hi = float(min(p.min() for p in pts)), float(max(p.max() for p in pts))
    window = (lo - 0.04 * (hi - lo), hi + 0.04 * (hi - lo))
    ticks = [t for t in MaxNLocator(nbins=5, steps=[1, 2, 5, 10]).tick_values(*window) if window[0] <= t <= window[1]]
    cols = 1 + len(pairs)
    height = 1.36 * len(rows) + 0.5
    fig, axs = plt.subplots(len(rows), cols, figsize=(TEXTW, height), squeeze=False,
                            gridspec_kw=dict(wspace=0.45, hspace=0.5))
    fig.subplots_adjust(left=0.12, right=0.99, top=1 - 0.22 / height, bottom=0.5 / height)
    for r, (row, axrow) in enumerate(zip(rows, axs, strict=True)):
        diff = row["diff"]
        scale = float(np.abs(diff).max()) or 1.0
        ax = axrow[0]
        ax.imshow(np.clip(0.5 + diff / (2 * scale), 0, 1), interpolation="none")      # the native pixels in the PDF
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.4)
            spine.set_color("#cccccc")
        if r == 0:
            ax.set_title(r"$o' - o$", fontsize=6.8, pad=3, color=INK)
        ax.set_ylabel(row["label"], fontsize=6.8, color=INK, labelpad=4, linespacing=1.3)
        for ax, (i, j) in zip(axrow[1:], pairs, strict=True):
            axis_0, axis_1, values, c = shadows[(i, j)]
            levels = np.linspace(float(values.min()), float(c), 7)
            shades = [plt.cm.Greys(v) for v in np.linspace(0.36, 0.14, len(levels) - 1)]   # the edge stays visible
            ax.contourf(axis_0, axis_1, values.T, levels=levels, colors=shades, zorder=1)
            ax.scatter(row["cloud"][:, i], row["cloud"][:, j], color=PERTURBED, alpha=0.5, zorder=2, **DOT)
            ax.scatter(row["clean"][:, i], row["clean"][:, j], color=CLEAN, alpha=0.5, zorder=3, **DOT)
            ax.set_xlim(*window)
            ax.set_ylim(*window)
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel(f"PC{i + 1}", fontsize=6.8, labelpad=1.0)
            ax.set_ylabel(f"PC{j + 1}", fontsize=6.8, labelpad=0.5)
            ax.set_axisbelow(True)                     # the grid under the shadow, which it would otherwise hide
            ax.grid(alpha=0.6, color=GRID, lw=0.5)
            ax.tick_params(length=2, width=0.5, pad=1.2, labelsize=6.3, colors=MUTED)
        axrow[1 + len(pairs) // 2].set_title(row["summary"], fontsize=6.8, pad=3, color=INK)
    handles = [Line2D([], [], ls="", marker="o", ms=3.0, mew=0, color=CLEAN),
               Line2D([], [], ls="", marker="o", ms=3.0, mew=0, color=PERTURBED),
               Patch(facecolor=plt.cm.Greys(0.24), edgecolor="none")]
    labels = [r"clean $P$", r"perturbed $Q$", r"$A_\tau$"]         # the draws shown, tau and the PCs: the caption
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=6.5,
               columnspacing=1.4, handlelength=1.6, borderaxespad=0.1, labelcolor=INK)
    save(fig, out, name, tight=False)
