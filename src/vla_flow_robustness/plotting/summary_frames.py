"""Cross-frame summaries: the three first-order rows against measured W2, the dose response against ||Delta o||, and
the patch scores, with one marker per study frame."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .style import FAMILY_COLOR, GRID, INK, MUTED, TEXTW, save, use_style

FAMILIES = ["brightness", "noise", "wrist_yaw", "patch_worst", "patch_random"]
FAMILY_LABEL = {"brightness": "brightness", "noise": "pixel noise", "wrist_yaw": "wrist camera yaw",
                "patch_worst": "worst patch", "patch_random": "random patch"}
FRAME_MARKERS = ["o", "s", "^", "D", "v", "P"]
FRAME_STYLES = ["-", "--", ":", "-.", (0, (5, 1, 1, 1)), (0, (1, 2))]
ROWS = {"1": "row 1 (theorem)", "2": "row 2, clean $J^z_k$", "3": "row 3, perturbed $J^{z\\prime}_k$"}
ROWS_CAPTION = (r"row 1: first order in $\Delta c$, clean $J^z_k$ (the theorem)  $\cdot$  "
                r"row 2: exact forcing $\phi_k$, clean $J^z_k$  $\cdot$  "
                r"row 3: exact forcing $\phi_k$, perturbed $J^{z\prime}_k$")


def frame_label(name):
    suite, task, phase = name.split("_")
    return f"{suite} {task[1:]}, " + ("pre-grasp" if phase == "pregrasp" else f"step {phase[4:]}")


def first_order(steps, frames, out):
    """Row r's first-order term over measured W2 at the last flow step, every condition of every frame."""
    use_style(7.5, 0.7)
    fig, axs = plt.subplots(1, 3, figsize=(TEXTW, 2.7), sharey=True, sharex=True, gridspec_kw=dict(wspace=0.1))
    fig.subplots_adjust(left=0.09, right=0.99, top=0.86, bottom=0.4)
    for ax, (row, title) in zip(axs, ROWS.items(), strict=True):
        for marker, frame in zip(FRAME_MARKERS, frames, strict=False):
            for c in steps[frame].values():
                e = c["rows"][row]["endpoint"]
                ax.plot(e["w2"], e["first_order_over_w2"], marker, ms=2.8, color=FAMILY_COLOR[c["family"]],
                        mec="white", mew=0.3, alpha=0.9)
        ax.axhline(1, color=INK, lw=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title, fontsize=6.8, pad=3)
        ax.set_xlabel(r"measured $W_2(P,Q)$", fontsize=7)
        ax.grid(alpha=0.6, color=GRID, lw=0.5)
        ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.3)
    axs[0].set_ylabel(r"first order / measured $W_2$", fontsize=7)
    fig.text(0.5, 0.965, ROWS_CAPTION, ha="center", va="top", fontsize=5.8, color=MUTED)
    legend(fig, frames)
    save(fig, out, "summary_first_order")


def dose_observation(doses, frames, out):
    """W2 against ||Delta o||, one panel per family, one line per frame."""
    use_style(7.5, 0.7)
    fig, axs = plt.subplots(1, 5, figsize=(TEXTW, 2.3), sharey=True, gridspec_kw=dict(wspace=0.12))
    fig.subplots_adjust(left=0.075, right=0.995, top=0.9, bottom=0.36)
    for ax, family in zip(axs, FAMILIES, strict=True):
        for style, marker, frame in zip(FRAME_STYLES, FRAME_MARKERS, frames, strict=False):
            rows = sorted((r for r in doses[frame]["rows"] if r["family"] == family and r["w2"] > 0),
                          key=lambda r: r["du_norm"])
            ax.plot([r["du_norm"] for r in rows], [r["w2"] for r in rows], ls=style, marker=marker, ms=2.2,
                    lw=0.9, color=FAMILY_COLOR[family])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(FAMILY_LABEL[family], fontsize=6.5, pad=2)
        ax.set_xlabel(r"$\|\Delta o\|_2$", fontsize=7)
        ax.grid(alpha=0.6, color=GRID, lw=0.5)
        ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6)
        ax.minorticks_off()
    axs[0].set_ylabel(r"$W_2$ (action units)", fontsize=7)
    handles = [Line2D([], [], ls=s, marker=m, ms=2.2, lw=0.9, color=MUTED)
               for s, m, _ in zip(FRAME_STYLES, FRAME_MARKERS, frames, strict=False)]
    fig.legend(handles, [frame_label(f) for f in frames], loc="lower center", bbox_to_anchor=(0.5, 0.0),
               ncol=min(len(frames), 3), fontsize=6, handlelength=2.6, columnspacing=1.2)
    save(fig, out, "summary_dose_observation")


def patch_scores(patches, frames, out):
    """Patch sensitivity s(R) of the worst and the random patch, and the median over all patches, per frame."""
    use_style(7.5, 0.7)
    fig, ax = plt.subplots(figsize=(TEXTW * 0.6, 1.8))
    x = np.arange(len(frames))
    for dx, key, label in ((-0.25, "worst", "worst patch"), (0.0, "random", "random patch")):
        ax.bar(x + dx, [float(patches[f][f"{key}_score"]) for f in frames], 0.25, label=label,
               color=FAMILY_COLOR[f"patch_{key}"])
    ax.bar(x + 0.25, [float(np.median(patches[f]["score"])) for f in frames], 0.25, label="median patch",
           color=MUTED)
    ax.set_xticks(x, [frame_label(f) for f in frames], fontsize=6, rotation=20, ha="right")
    ax.set_yscale("log")
    ax.set_ylabel(r"patch score $s(R)$", fontsize=7)
    ax.grid(axis="y", alpha=0.6, color=GRID, lw=0.5)
    ax.legend(fontsize=6)
    save(fig, out, "summary_patch_scores")


def legend(fig, frames):
    fam = [Line2D([], [], ls="", marker="o", ms=3, color=FAMILY_COLOR[f]) for f in FAMILIES]
    frm = [Line2D([], [], ls="", marker=m, ms=3, color=MUTED) for m, _ in zip(FRAME_MARKERS, frames, strict=False)]
    fig.legend(fam + frm, [FAMILY_LABEL[f] for f in FAMILIES] + [frame_label(f) for f in frames],
               loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=6, columnspacing=1.0,
               handletextpad=0.2)


def first_order_validation(steps, frames, out):
    """Per-draw relative error of the first-order term against the measured deviation, against ||Delta o||.

    Where the linearization is valid this must fall to zero with the perturbation, so the small-dose end of each
    panel is a check on the method itself rather than on the policy: a frame whose curve flattens above zero is one
    whose Jacobian does not describe its own neighbourhood. Family is carried by the panel title, frame by marker
    and line style, so no series is identified by colour alone."""
    use_style(7.5, 0.7)
    fams = [f for f in FAMILIES if any(c["family"] == f for s in steps.values() for c in s.values())]
    fig, axs = plt.subplots(1, len(fams), figsize=(TEXTW, 2.0), sharey=True, sharex=True, squeeze=False,
                            gridspec_kw=dict(wspace=0.1))
    fig.subplots_adjust(left=0.085, right=0.995, top=0.88, bottom=0.34)
    for ax, fam in zip(axs[0], fams, strict=True):
        for marker, ls, frame in zip(FRAME_MARKERS, FRAME_STYLES, frames, strict=False):
            cs = sorted((c for c in steps[frame].values() if c["family"] == fam), key=lambda c: c["du_norm"])
            rel = [c["rows"]["1"]["endpoint"].get("rel", float("nan")) for c in cs]
            rel = [float("nan") if r is None else r for r in rel]
            if not np.any(np.isfinite(rel)):
                continue
            ax.plot([c["du_norm"] for c in cs], rel, ls=ls, marker=marker, ms=2.4, mew=0,
                    color=FAMILY_COLOR[fam], lw=1.0, alpha=0.9)
        ax.axhline(1.0, color=INK, lw=0.7)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(FAMILY_LABEL[fam], fontsize=6.4, pad=2.5)
        ax.set_xlabel(r"$\|\Delta o\|_2$", fontsize=6.8, labelpad=1.5)
        ax.grid(alpha=0.6, color=GRID, lw=0.5)
        ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.2)
    axs[0, 0].set_ylabel("first-order relative error", fontsize=6.8)
    handles = [Line2D([], [], color=MUTED, ls=ls, marker=m, ms=2.4, mew=0, lw=1.0)
               for m, ls in zip(FRAME_MARKERS, FRAME_STYLES, strict=False)][: len(frames)]
    fig.legend(handles, [frame_label(f) for f in frames], loc="lower center", bbox_to_anchor=(0.54, 0.0),
               ncol=3, fontsize=6.0, columnspacing=1.2, handlelength=2.4, borderaxespad=0.1)
    save(fig, out, "summary_first_order_validation", tight=False)
