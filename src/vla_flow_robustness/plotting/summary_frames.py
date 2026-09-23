"""Cross-frame summaries: the three first-order rows against measured W2, the perturbation_scale response against ||Delta o||, and
the patch scores, with one marker per study frame."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .style import COMMON_SCALE, FAINT, FAMILY_COLOR, GRID, INK, MUTED, TEXTW, save, use_style
from .style import PANEL_TITLE as STYLE_TITLE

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


def frame_row(conditions):
    """Which first-order row the bound of this frame is driven by: "0" (a priori, Delta c-hat = J_VLM Delta o)
    where run_apriori covered it, "1" (the exact Delta c) otherwise.

    THIS MUST BE ON THE PAGE. Row 0's relative error is about a decade above row 1's at the same size -- that is
    the whole point of the first_order_ablation figure -- so a cross-frame panel that draws row 0 for the frames
    with an a-priori run and row 1 for the two pre-grasp frames without one makes those two look an order of
    magnitude better for a reason that has nothing to do with the frame. style.driver refuses the same mixing
    inside a single-frame figure; here the frames are the series, so the row goes in each frame's label instead.
    """
    rows = {c["bound"]["row"] for c in conditions.values()}
    return rows.pop() if len(rows) == 1 else "mixed"


def row_note(steps, frames):
    """A suffix for a frame's legend label, empty when every frame drawn uses the same row."""
    rows = {f: frame_row(steps[f]) for f in frames}
    if len(set(rows.values())) <= 1:
        return dict.fromkeys(frames, "")
    return {f: f"  (row {r})" for f, r in rows.items()}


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


def perturbation_scale_observation(scales, frames, out):
    """W2 against ||Delta o||, one panel per family, one line per frame."""
    use_style(7.5, 0.7)
    fig, axs = plt.subplots(1, 5, figsize=(TEXTW, 2.3), sharey=True, gridspec_kw=dict(wspace=0.12))
    fig.subplots_adjust(left=0.075, right=0.995, top=0.9, bottom=0.36)
    for ax, family in zip(axs, FAMILIES, strict=True):
        for style, marker, frame in zip(FRAME_STYLES, FRAME_MARKERS, frames, strict=False):
            rows = sorted((r for r in scales[frame]["rows"] if r["family"] == family and r["w2"] > 0),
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
    save(fig, out, "summary_perturbation_scale")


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


MAX_PANELS = 5            # 5.5 in of text width: below ~1.1 in a panel the titles and the decade labels collide


def first_order_validation(steps, frames, out, trusted_n_eff=10.0):
    """One figure per group of at most MAX_PANELS families; the rest go to `_2`, `_3`, ...

    Ten families in one 5.5-inch row gave each panel 0.55 in, at which the titles run into one another
    ("brightness directionpixel-noise directioncontrast direction...") and every x tick label overlaps its
    neighbour. Chunking is the fix, not a smaller font: the fonts are already at 6.2-6.8 pt final size.
    """
    present = {c["family"] for s in steps.values() for c in s.values()}
    fams = [f for f in (COMMON_SCALE if present & set(COMMON_SCALE[:3]) else FAMILIES) if f in present]
    for i in range(0, len(fams), MAX_PANELS):
        group = fams[i:i + MAX_PANELS]
        _validation_panels(steps, frames, out, group, trusted_n_eff,
                           "summary_first_order_validation" + (f"_{i // MAX_PANELS + 1}" if i else ""))


def _validation_panels(steps, frames, out, fams, trusted_n_eff, name):
    """Relative error of the first-order term against the measured deviation, against ||Delta o||, for every frame.

    Where the linearization is valid this must fall to zero with the perturbation, so the small-size end of each
    panel is a check on the method itself rather than on the policy. The two rows are two statistics of one error.
    Above, the MEDIAN of the per-draw ratios: what the linearization does to a typical draw. Below, the ratio of rms
    over draws: the statistic the bound is built from, which a couple of draws can own; a marker is hollow where its
    residual rests on fewer than `trusted_n_eff` draws or the measured shift is at the float32 floor. The curve is
    that of the row the bound is driven by (the a-priori row 0 where run_apriori exists). Family is carried by the
    panel title and frame by marker and line style, so no series is identified by colour alone.
    """
    use_style(7.5, 0.7)
    note = row_note(steps, frames)
    mixed = any(note.values())
    fig, axs = plt.subplots(2, len(fams), figsize=(TEXTW, 3.8 if mixed else 3.4), sharey="row", sharex=True,
                            squeeze=False, gridspec_kw=dict(wspace=0.1, hspace=0.12))
    fig.subplots_adjust(left=0.115, right=0.995, top=0.93, bottom=0.3 if mixed else 0.2)
    for j, fam in enumerate(fams):
        for marker, ls, frame in zip(FRAME_MARKERS, FRAME_STYLES, frames, strict=False):
            cs = sorted((c for c in steps[frame].values() if c["family"] == fam), key=lambda c: c["du_norm"])
            if not cs:
                continue
            x = np.array([c["du_norm"] for c in cs])
            ends = [c["rows"][c["bound"]["row"]]["endpoint"] for c in cs]
            resolved = np.array([c.get("resolved") is not False for c in cs])
            for i, key in enumerate(("rel_median", "rel")):
                y = np.array([e.get(key) if e.get(key) is not None else np.nan for e in ends], dtype=float)
                ok = resolved if i == 0 else resolved & np.array([e["n_eff_resid"] >= trusted_n_eff for e in ends])
                axs[i, j].plot(x, y, ls=ls, color=FAMILY_COLOR[fam], lw=1.0, zorder=3)
                style = dict(ls="", marker=marker, ms=2.4, mec=FAMILY_COLOR[fam], zorder=4)
                axs[i, j].plot(x[ok], y[ok], mfc=FAMILY_COLOR[fam], mew=0, **style)
                axs[i, j].plot(x[~ok], y[~ok], mfc="white", mew=0.6, **style)
        for i in range(2):
            ax = axs[i, j]
            ax.axhline(1.0, color=INK, lw=0.7, zorder=1)
            ax.axhline(0.1, color=FAINT, lw=0.9, ls=(0, (1, 1.2)), zorder=1)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(alpha=0.6, color=GRID, lw=0.5)
            ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.2)
        # " direction" on every title costs 40% of a 1.1-inch panel and pushed the last one off the page
        axs[0, j].set_title(STYLE_TITLE.get(fam, fam).replace(" direction", ""), fontsize=6.4, pad=2.5)
        axs[1, j].set_xlabel(r"$\|\Delta o\|_2$", fontsize=6.8, labelpad=1.5)
    axs[0, 0].set_ylabel("median per-draw\nrelative error", fontsize=6.8)
    axs[1, 0].set_ylabel("ratio of rms\n(the bound's statistic)", fontsize=6.8)
    handles = [Line2D([], [], color=MUTED, ls=ls, marker=m, ms=2.4, mew=0, lw=1.0)
               for m, ls in zip(FRAME_MARKERS, FRAME_STYLES, strict=False)][: len(frames)]
    handles.append(Line2D([], [], color=MUTED, ls="", marker="o", ms=2.4, mfc="white", mew=0.6))
    labels = [frame_label(f) + note[f] for f in frames] + ["hollow: few draws, or at the float32 floor"]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.095 if mixed else 0.0), ncol=3,
               fontsize=6.0, columnspacing=1.2, handlelength=2.4, borderaxespad=0.1)
    if mixed:                                   # the panels are not one quantity: say so, do not let it pass
        fig.text(0.5, 0.015, "row 0 = a-priori $\\widehat{\\Delta c}$, row 1 = exact $\\Delta c$ (no run_apriori):\n"
                             "a row-1 frame sits about a decade lower for that reason alone",
                 ha="center", va="bottom", fontsize=5.6, color=MUTED, linespacing=1.4)
    save(fig, out, name, tight=False)


def crossing(x, y, level=0.10):
    """The size ||Delta o|| at which y first exceeds `level`, by log interpolation; None if it starts above it,
    inf if it never does."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    keep = np.isfinite(y) & (y > 0)
    x, y = x[keep], y[keep]
    over = np.flatnonzero(y > level)
    if len(x) == 0 or (len(over) and over[0] == 0):
        return None
    if not len(over):
        return float("inf")
    i = over[0]
    f = (np.log(level) - np.log(y[i - 1])) / (np.log(y[i]) - np.log(y[i - 1]))
    return float(np.exp(np.log(x[i - 1]) + f * (np.log(x[i]) - np.log(x[i - 1]))))


def tables(steps, gains, frames, out):
    """table_linear_range.csv: per family and frame, the size ||Delta o|| up to which the relative error of the
    bound's first-order row stays under 10%, by its median and by its rms ratio ("-" if it is never under, "all" if
    never over), and the median n_eff of the clean flow's gain. table_error_channels.csv: at the first size whose
    median error exceeds 10%, the accumulated channel with the largest median per-draw norm at the endpoint; a *
    marks a cell where the rms would name another channel or rests on fewer than 10 draws."""
    present = {c["family"] for s in steps.values() for c in s.values()}
    fams = [f for f in (COMMON_SCALE if present & set(COMMON_SCALE[:3]) else FAMILIES) if f in present]

    def cell(v):
        return "-" if v is None else "all" if v == float("inf") else f"{v:.3g}"

    # The row each frame's number comes from goes in the file. Row 0 and row 1 are different quantities and a
    # reader comparing two columns without it is comparing two things.
    rows_of = {f: frame_row(steps[f]) for f in frames}
    lines = ["family,statistic," + ",".join(frames), "# first-order row," + ",".join(rows_of[f] for f in frames)]
    chan = ["family," + ",".join(frames), "# first-order row," + ",".join(rows_of[f] for f in frames)]
    for fam in fams:
        per = {"rel_median": [], "rel": []}
        dominant = []
        for frame in frames:
            cs = sorted((c for c in steps[frame].values() if c["family"] == fam and c.get("resolved") is not False),
                        key=lambda c: c["du_norm"])
            ends = [c["rows"][c["bound"]["row"]]["endpoint"] for c in cs]
            x = [c["du_norm"] for c in cs]
            for key in per:
                per[key].append(cell(crossing(x, [e.get(key) for e in ends]) if cs else None))
            broke = next((c for c, e in zip(cs, ends, strict=True) if (e.get("rel_median") or 0) > 0.10), None)
            if broke is None:
                dominant.append("-")
                continue
            end = (broke.get("channels") or [None])[-1]
            if end is None:
                dominant.append("-")
                continue
            names = [k for k in ("vlm_linearization", "context_curvature", "state_pair") if k in end]
            by_median = max(names, key=lambda k: end[f"median_{k}"])
            flag = "*" if max(names, key=lambda k: end[k]) != by_median or end[f"n_eff_{by_median}"] < 10 else ""
            dominant.append(by_median + flag)
        for key, values in per.items():
            lines.append(f"{fam},{key}," + ",".join(values))
        chan.append(f"{fam}," + ",".join(dominant))
    (out / "table_linear_range.csv").write_text("\n".join(lines) + "\n")
    (out / "table_error_channels.csv").write_text("\n".join(chan) + "\n")
