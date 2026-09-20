"""Paired RMS and W2 between the clean and perturbed executed-chunk clouds, against each family's own level (the
patch directions against ||Delta o||); plot_against puts every family on one measured size axis."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .style import FAINT, FAMILY_COLOR, FAMILY_LABEL, FAMILY_MARKER, GRID, INK, MUTED, TEXTW, save, use_style

FAMILIES = tuple(FAMILY_COLOR)
YAW_FLOOR = 0.05          # below it the wrist render changes by whole 8-bit steps, not in proportion to the angle
PANELS = {                # panel: (families, x key, x label, ticks)
    "brightness": (("brightness",), "level", "brightness factor", (1.05, 1.4, 1.8, 2.2, 2.5)),
    "noise": (("noise",), "level", "pixel-noise std", (0.01, 0.05, 0.2, 0.6)),
    "wrist_yaw": (("wrist_yaw",), "level", "wrist yaw (degrees)", (0.05, 0.2, 0.5, 2.0, 5.0, 20.0)),
    "patch": (("patch_worst", "patch_random"), "du_norm", r"patch direction $\|\Delta o\|$", (0.01, 0.1, 1.0, 10.0)),
}
FLOOR_STYLE = dict(color=FAINT, lw=1.0, ls=(0, (1, 1.2)))


def series(dose):
    """Per family with data, its rows with a nonzero shift, in level order."""
    rows = {f: [r for r in dose["rows"] if r["family"] == f and r["paired_rms"] > 0] for f in FAMILIES}
    return {f: s for f, s in rows.items() if s}


def plot(dose, out):
    use_style(7.5, 0.7)
    rows = {f: [r for r in s if f != "wrist_yaw" or r["level"] >= YAW_FLOOR] for f, s in series(dose).items()}
    panels = [spec for spec in PANELS.values() if any(rows.get(f) for f in spec[0])]
    ys = [r[k] for s in rows.values() for r in s for k in ("paired_rms", "w2")] + [dose["floor"]]
    fig, axs = plt.subplots(1, len(panels), figsize=(TEXTW, 2.05), sharey=True, squeeze=False,
                            gridspec_kw=dict(wspace=0.08))
    fig.subplots_adjust(left=0.085, right=0.995, top=0.97, bottom=0.3)
    for ax, (families, key, xlabel, ticks) in zip(axs[0], panels, strict=True):
        ax.axhline(dose["floor"], **FLOOR_STYLE)
        for f in families:
            x = [r[key] for r in rows.get(f, [])]
            ax.plot(x, [r["paired_rms"] for r in rows.get(f, [])], "-", color=FAMILY_COLOR[f], lw=1.6)
            ax.plot(x, [r["w2"] for r in rows.get(f, [])], "o", color=INK, ms=2.4, zorder=4)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{v:g}" for v in ticks], fontsize=6.5)
        ax.minorticks_off()
        ax.set_xlabel(xlabel, fontsize=6.6, labelpad=1.5)
        ax.set_ylim(min(ys) / 1.8, max(ys) * 1.8)
        ax.grid(alpha=0.6, color=GRID, lw=0.5)
        ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.3)
    axs[0, 0].set_ylabel("distance (action units)", fontsize=7)
    handles = [Line2D([], [], color=MUTED, lw=1.6), Line2D([], [], ls="", marker="o", color=INK, ms=2.4),
               Line2D([], [], **FLOOR_STYLE)]
    labels = ["paired RMS (shared noise)", r"$W_2$ (optimal assignment)", "unpaired clean-vs-clean floor"]
    patch = [f for f in PANELS["patch"][0] if f in rows]
    handles += [Line2D([], [], color=FAMILY_COLOR[f], lw=1.6) for f in patch]
    labels += [FAMILY_LABEL[f] for f in patch]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.54, 0.0), ncol=3, fontsize=6.4,
               columnspacing=1.4, handlelength=1.8, borderaxespad=0.1)
    save(fig, out, "dose_response", tight=False)


def plot_against(dose, out, key, xlabel, name):
    """W2 of every family against its measured size x = row[key], one shared panel. The paired RMS is left out: at
    this frame it equals W2 to four digits (the shared-noise pairing is the optimal assignment)."""
    use_style(7.5, 0.7)
    rows = series(dose)
    fig, ax = plt.subplots(figsize=(TEXTW, 2.35))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.97, bottom=0.31)
    ax.axhline(dose["floor"], **FLOOR_STYLE)
    style = {f: dict(color=FAMILY_COLOR[f], lw=1.2, marker=FAMILY_MARKER[f], ms=3.5, mew=0) for f in rows}
    for f, s in rows.items():
        ax.plot([r[key] for r in s], [r["w2"] for r in s], "-", **style[f])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel, fontsize=7, labelpad=1.5)
    ax.set_ylabel(r"$W_2$ (action units)", fontsize=7)
    ax.grid(alpha=0.6, color=GRID, lw=0.5)
    ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.5)
    handles = [Line2D([], [], **style[f]) for f in rows] + [Line2D([], [], **FLOOR_STYLE)]
    labels = [FAMILY_LABEL[f] for f in rows] + ["unpaired clean-vs-clean floor"]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.535, 0.0), ncol=3, fontsize=6.4,
               columnspacing=1.4, handlelength=2.2, borderaxespad=0.1)
    save(fig, out, name, tight=False)
