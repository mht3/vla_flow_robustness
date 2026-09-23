"""How far the executed action distribution moves as a perturbation grows, against the W2 bound, one panel per
perturbation family.

Per panel, all measured on the same draws so a panel never mixes sample sizes:

    W2(P, Q)                    optimal-assignment distance between the clean and perturbed executed chunks. This IS
                                the paired RMS: the assignment re-pairs no draw in 263 of spatial_t0's 284
                                conditions (coupling_excess exactly 0) and the excess where it does is ~1e-8
                                relative, so the two are one series and the legend states the agreement. The band
                                comes back only if some drawn condition exceeds EXCESS_VISIBLE
    W2 bound                    B = first-order term + the nonlinear terms bounded with the curvature constants, as
                                the collector records it (style.bound_label names it). It exists only at the sizes
                                run_direction_gap measured a constant at -- seven of the thirty drawn on this frame
                                -- so every point it rests on carries a marker, and a size whose constant was
                                measured and whose envelope then DIVERGED is marked with an open triangle at the top
                                of the panel rather than silently dropped
    bound with true Delta c     the same bound driven by the measured Delta c instead of Delta c-hat = J_VLM Delta o,
                                so without the backbone-curvature term: the gap to the W2 bound is what estimating the
                                context displacement costs
    unpaired W2(P, P)           W2 between two independent clean samples of the same size: the noise of an unpaired
                                comparison. NOT the resolution of these dots -- the shared-noise pairing resolves far
                                below it, which is why most of every panel lies under it
    float32 floor (x10)         what the run can resolve along THIS direction, from the family's 1e-4 control. This
                                is the limit that matters, five decades under the unpaired baseline; a dot inside it
                                is drawn hollow because it is roundoff, not a shift

plot() draws the image operators in their own physical units (brightness factor, pixel-noise std, wrist yaw in
degrees) and the two patch directions in ||Delta o||; plot_observation() draws the same five families at the sizes
||Delta o|| common to every family, down to the linear regime the 8-bit operators cannot reach.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from .style import (
    CLEAN_BASELINE,
    DU_MAX,
    DU_SMALL,
    FAINT,
    FAMILY_COLOR,
    FAMILY_MARKER,
    GRID,
    INK,
    KNOWN_LABEL,
    MAIN_SCALE,
    MUTED,
    OPERATOR_SUFFIX,
    PANEL_TITLE,
    PROPAGATED_LABEL,
    TEXTW,
    bound_label,
    du_axis,
    resolved,
    save,
    shown,
    use_style,
)

DU = r"$\|\Delta o\|_2$"
PANELS = {                # family: (x label, ticks)
    "brightness": ("brightness factor $-$ 1", (0.05, 0.4, 1.5)),
    "noise": ("pixel-noise std", (0.01, 0.1, 0.6)),
    "wrist_yaw": ("wrist yaw (deg)", (0.1, 1.0, 10.0)),
    "patch_worst": (DU, (0.001, 0.1, 10)),
    "patch_random": (DU, (0.001, 0.1, 10)),
}
PHYSICAL = tuple(PANELS)
BOUND_STYLE = dict(lw=1.2, ls=(0, (6, 3)), zorder=5)            # long dashes: the a priori bound
KNOWN_STYLE = dict(lw=1.6, ls=(0, (0.1, 2.2)), dash_capstyle="round", zorder=6)   # round dots, on top: measured Delta c
PROP_STYLE = dict(lw=1.3, ls="-", zorder=5.5)                 # solid: the a priori bound with the direction kept
# MARKERS ONLY ON A SPARSE BOUND. Where a bound exists at fewer than half the drawn sizes, a marker on each of its
# points is the only way to see how little the polyline rests on; where it exists at (nearly) every size, as on
# spatial_t0_step20 now, the markers repeat the W2 dots' x positions, bury the dash patterns and are left off.
BOUND_MARK = dict(ms=3.0, mew=0.0)
KNOWN_MARK = dict(ms=2.6, mew=0.0)
PROP_MARK = dict(ms=3.0, mew=0.0)
RMS_STYLE = dict(lw=3.2, alpha=0.3, zorder=7)   # a translucent band above the bounds, so it stays visible on them, with a
HALO = dict(color="white", lw=2.6, zorder=4)     # white halo, so a bound that coincides with W2 is still seen
W2_STYLE = dict(ls="", marker="o", ms=2.4, color=INK, mec=INK, mew=0.5, zorder=9)   # above the band
BASELINE_STYLE = dict(color=MUTED, lw=0.9, ls=(0, (6, 2, 1, 2)), zorder=4.5)   # dash-dot, above the bounds' halos
OFF_PAGE = 1e30           # where a diverged bound is drawn: through the top of the panel
DIVERGED_STYLE = dict(ls="", marker="^", ms=4.0, mfc="white", mew=0.8, zorder=10)            # eq. 41: open
PROP_DIVERGED_STYLE = dict(ls="", marker="^", ms=4.0, mew=0.8, zorder=10)                    # direction kept: filled
DIVERGED_LABEL = "operator-norm envelope diverged"
PROP_DIVERGED_LABEL = "direction-kept envelope diverged"
HANDLE = 3.2              # legend handle length: long enough to show a (6, 3) dash as dashes, not as a solid stub
BELOW_LABEL = r"hollow: below $W_2$, within float32 noise"
# W2 and the paired RMS are the SAME measurement here. The optimal assignment re-pairs no draw in 263 of this
# frame's 284 conditions (coupling_excess exactly 0), and where it does the excess is ~1e-8 relative -- eight
# decades below anything a log panel can show. Drawing both puts one number on the page twice, as a 3.2 pt band
# under a 2.4 pt dot, which additionally hides the bound wherever the bound is tight. So: one series, and the
# agreement stated rather than drawn. EXCESS_VISIBLE is the relative excess at which the band comes back.
EXCESS_VISIBLE = 1e-3


def level(c):
    """The family's own scale, 0 at the clean frame: brightness factor - 1, noise std, yaw degrees; ||Delta o|| for a
    direction."""
    if c["family"].startswith(("patch", "ray")):
        return c["du_norm"]
    return c["theta"]


def bound_curve(ax, x, values, color, style, marker=None, mark=None):
    """A stored bound per condition as one line, on a white halo so it stays visible where it lies on the measured
    shift; a diverged bound (None) is drawn off the top of the panel. `marker` puts a dot on every point the curve
    actually rests on, which is the only way to see how sparse the bound's sizes are."""
    y = [upward(v) for v in values]
    ax.plot(x, y, **HALO)
    ax.plot(x, y, color=color, **style)
    if marker is not None:
        ax.plot(x, y, ls="", marker=marker, color=color, zorder=style.get("zorder", 5) + 0.5, **(mark or {}))


def diverged(c):
    """Whether this condition HAS a curvature constant but its envelope ran away, so B is infinite rather than
    simply absent. The two are one `None` in the JSON (collect_figure_data.finite) and mean opposite things: a
    missing constant is a gap in the sweep, a diverged envelope is a result."""
    b = c["bound"]
    return b.get("B") is None and b.get("constants") is not None


def prop_diverged(c):
    """Whether this condition's direction-kept bound was computed but its envelope ran away (the same None as a
    missing one in the JSON; its slacks are recorded only when it was computed)."""
    b = c["bound"]
    return b.get("B_propagated") is None and b.get("slack_context_propagated") is not None


def sparse(xs, x):
    """Whether a curve resting on the sizes `xs` covers under half of the drawn sizes `x`, so it needs markers."""
    return len(xs) < len(x) / 2


def upward(v):
    """A stored bound as a number to draw: a diverged one (None) is drawn off the top of the panel."""
    return OFF_PAGE if v is None else v


PREDICTION_LABELS = (r"$W_2$ prediction (all $M=0$)", r"prediction, true $\Delta c$ ($M=0$)")


def curves(c, prediction):
    """The dashed/dotted/solid values of a condition: the W2 bound of eq. 41, our bound with the true Delta c and the
    direction-kept bound B_propagated (nan where the condition has none), or with every curvature constant set to 0
    (prediction) the first-order terms they are built on, row 0 (Delta c-hat) and row 1 (the measured Delta c)."""
    if prediction:
        return c["bound"]["first_order"], c["rows"]["1"]["endpoint"]["first_order"], np.nan
    exact = c["bound"].get("B_exact_context")
    if c["bound"].get("exact_context_resolved") is False:   # the measured Delta c is within ten backbone noise floors
        exact = np.nan
    B = c["bound"]["B"]                      # null when the condition has no curvature constant: no bound to draw
    prop = c["bound"].get("B_propagated")
    return np.nan if B is None else B, exact, np.nan if prop is None else prop


def prediction_limit(cs, tol=0.1, start=0.1):
    """The first measured size >= `start` at which the first-order prediction (the first term of eq. 47, the M = 0
    curve) leaves the measured W2 by more than `tol`, or None. Every panel runs to DU_SMALL..DU_MAX = 1e-2..250, a
    little past where the prediction gives out on every family, so the panels match and the gap between the
    prediction and the bound figure is the curvature terms. Sizes under `start` are not tested: there the weakest
    direction's measured W2 still carries the float32 noise of the backbone (brightness, ~20% at 1e-2)."""
    for c in cs:
        if c["theta"] >= start * (1 - 1e-3) and c["w2"] > 0 and abs(c["bound"]["first_order"] / c["w2"] - 1) > tol:
            return c["du_norm"]
    return None


def decade_ticks(lo, hi):
    """Every other power of ten inside [lo, hi], from the lowest: three or four labels on a narrow log axis."""
    e = np.arange(np.ceil(np.log10(lo)), np.floor(np.log10(hi)) + 1)
    return 10.0 ** e[::2]


def plot_families(conditions, floor, out, name, families, x_of, shared_x, prediction=False, logy=True, floors=None):
    """One panel per family. shared_x: the common ||Delta o|| axis, drawn 2 x 3 with the legend in the sixth cell and
    each panel's x fitted to its family (the patches start at 0.001, the directions reach 500), so the small sizes
    where the bound tracks W2 get the width; otherwise a 1 x 5 row in each family's physical units."""
    use_style(7.5, 0.7)
    # PRE-EXISTING CRASH: this filter used `w2 > 0` alone while `drawn` below also applies shown(). On
    # object_t5_step40, ray_contrast/zoom/gaussian_blur/saturation each hold exactly one condition, the
    # 1e-4 CONTROL, which has w2 > 0 but is not shown() -- so the family survived here with no conditions
    # left, and `zip(..., strict=True)` over an empty cs raised
    # "not enough values to unpack (expected 2, got 0)". make_figures died on that whole frame.
    def drawable(c):
        # A size whose measured shift is within ten float32 floors of its own direction is roundoff, not a shift.
        # It used to be drawn as a hollow dot beside the floor line; now the family simply starts above its floor,
        # which needs no extra line and no extra legend entry to read.
        return c["w2"] > 0 and resolved(c) and (not shared_x or shown(c))

    families = [f for f in families if any(c["family"] == f and drawable(c) for c in conditions.values())]
    drawn = [c for c in conditions.values() if c["family"] in families and drawable(c)]
    measured = [v for c in drawn for v in (c["w2"], c["paired_rms"]) if v > 0]
    if np.isfinite(floor) and floor > 0:
        measured.append(floor)
    if shared_x:
        full = len(families) > 5                # six panels: the legend goes below instead of in the spare cell
        fig, axs = plt.subplots(2, 3, figsize=(TEXTW, 4.1 if full else 3.6), sharey=True,
                                gridspec_kw=dict(wspace=0.12, hspace=0.42))
        fig.subplots_adjust(left=0.085, right=0.99, top=0.95, bottom=0.2 if full else 0.08)
        panels, spare = axs.flat[: len(families)], axs.flat[len(families):]
    else:
        fig, axs = plt.subplots(1, len(families), figsize=(TEXTW, 2.25), sharey=True, squeeze=False,
                                gridspec_kw=dict(wspace=0.12))
        fig.subplots_adjust(left=0.085, right=0.99, top=0.9, bottom=0.36)
        panels, spare = axs[0], []
    floors = floors or {}
    # Does the paired RMS carry anything the W2 dots do not, anywhere on this figure? Almost never: see
    # EXCESS_VISIBLE. Decided once for the whole figure so a panel never silently gains a series.
    excess = max((c["coupling_excess"] / c["w2"] for c in drawn if c["w2"] > 0), default=0.0)
    show_rms = excess > EXCESS_VISIBLE
    known = propagated = marked = False
    hi = max(measured) * 6
    for ax, f in zip(panels, families, strict=True):
        cs = sorted((c for c in drawn if c["family"] == f), key=x_of)
        x, color = [x_of(c) for c in cs], FAMILY_COLOR[f]
        if np.isfinite(floor):
            ax.axhline(floor, **BASELINE_STYLE)
        if logy:
            ax.set_yscale("log")
            ax.set_ylim(min(measured) / 2, hi)   # a bound above it leaves through the top
        else:
            # A linear axis over six decades of data shows only the largest one; the small sizes -- where the
            # bound is tight and the paper's claim lives -- collapse onto zero. Kept to the measured range so the
            # large end is at least readable, and the bound leaves through the top as on the log axis.
            ax.set_ylim(0, max(measured) * 1.6)
        if show_rms:
            ax.plot(x, [c["paired_rms"] for c in cs], color=color, **RMS_STYLE)
        bound, exact, prop = zip(*(curves(c, prediction) for c in cs), strict=True)
        # Only the sizes with a measured curvature constant carry a bound; the rest are nan. Draw the bound on its
        # OWN x-subset, or the finite points sit isolated between nans and no line segment ever connects them.
        xb = [v for v, b in zip(x, bound, strict=True) if b == b]
        yb = [b for b in bound if b == b]
        mark = FAMILY_MARKER.get(f, "o")
        if xb:
            marked |= sparse(xb, x)
            bound_curve(ax, xb, yb, color, BOUND_STYLE, mark if sparse(xb, x) else None, BOUND_MARK)
        if any(v is not None and v == v for v in exact):
            known = True
            xe = [v for v, e in zip(x, exact, strict=True) if e is not None and e == e]
            ye = [e for e in exact if e is not None and e == e]
            marked |= sparse(xe, x)
            bound_curve(ax, xe, ye, color, KNOWN_STYLE, mark if sparse(xe, x) else None, KNOWN_MARK)
        if xp := [v for v, b in zip(x, prop, strict=True) if b == b]:
            propagated = True
            marked |= sparse(xp, x)
            bound_curve(ax, xp, [b for b in prop if b == b], color, PROP_STYLE, mark if sparse(xp, x) else None,
                        PROP_MARK)
        ax.plot(x, [c["w2"] for c in cs], mfc=INK, **W2_STYLE)
        du_axis(ax, *((DU_SMALL, DU_MAX) if shared_x else (min(x), max(x) * 1.8)))
        ax.set_xlabel(DU if shared_x else PANELS[f][0], fontsize=6.8, labelpad=1.5)
        ax.set_title(PANEL_TITLE[f], fontsize=6.6, pad=2.5, color=INK)
        ax.grid(alpha=0.6, color=GRID, lw=0.5)
        ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.3)
    for row in (axs if shared_x else axs[:1]):
        row[0].set_ylabel("action units", fontsize=7)
    w2_label = r"measured $W_2(P,Q)$" + ("" if show_rms else " (= paired RMS)")
    handles, labels = [Line2D([], [], mfc=INK, **W2_STYLE)], [w2_label]
    legend_mark = dict(marker="o") if marked else {}
    if show_rms:
        handles.append(Line2D([], [], color=MUTED, **RMS_STYLE))
        labels.append("paired RMS (shared noise)")
    # Only a series that was DRAWN gets a legend entry. On the appendix families no condition carries a curvature
    # constant, so the bound was advertised in the legend of a figure that never drew it.
    if any(b == b for c in drawn for b in (curves(c, prediction)[0],)):
        handles.append(Line2D([], [], color=MUTED, **legend_mark, **BOUND_MARK, **BOUND_STYLE))
        labels.append(PREDICTION_LABELS[0] if prediction else bound_label(drawn) + (OPERATOR_SUFFIX * propagated))
    if propagated:
        handles.append(Line2D([], [], color=MUTED, **legend_mark, **PROP_MARK, **PROP_STYLE))
        labels.append(PROPAGATED_LABEL)
    if known:
        handles.append(Line2D([], [], color=MUTED, **legend_mark, **KNOWN_MARK, **KNOWN_STYLE))
        labels.append(PREDICTION_LABELS[1] if prediction else KNOWN_LABEL)
    handles.append(Line2D([], [], **BASELINE_STYLE))
    labels.append(CLEAN_BASELINE)
    for ax in spare:
        ax.set_axis_off()
    if len(spare):                              # the free sixth cell holds the legend
        spare[0].legend(handles, labels, loc="center left", fontsize=6.2, handlelength=HANDLE, handletextpad=0.6,
                        borderaxespad=0.0, bbox_to_anchor=(-0.08, 0.5))
    else:
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3 if len(labels) <= 4 else 2,
                   fontsize=6.2, columnspacing=1.4, handlelength=HANDLE, borderaxespad=0.1)
    save(fig, out, name, tight=False)


def plot(conditions, floor, out, floors=None):
    plot_families(conditions, floor, out, "perturbation_scaling", PHYSICAL, level, shared_x=False, floors=floors)


def plot_ratio(conditions, out, families=MAIN_SCALE, name="bound_ratio"):
    """B / W2 for the a priori bound and the bound with the measured Delta c against ||Delta o||, one panel per
    family: 1 is tight, and the size at which each curve leaves 1 is where the bound starts to diverge from the
    measurement."""
    use_style(7.5, 0.7)
    # the sizes Fig. 4 draws: shown() and resolved(), so a float32-floor ratio never enters this figure alone
    kept = [c for c in conditions.values() if c["w2"] > 0 and shown(c) and resolved(c)]
    families = [f for f in families if any(c["family"] == f for c in kept)]
    if not families:
        return
    full = len(families) > 5                    # six panels: the legend goes below instead of in the spare cell
    fig, axs = plt.subplots(2, 3, figsize=(TEXTW, 4.0 if full else 3.6), sharey=True,
                            gridspec_kw=dict(wspace=0.12, hspace=0.42))
    fig.subplots_adjust(left=0.115, right=0.99, top=0.95, bottom=0.2 if full else 0.08)
    panels, spare = axs.flat[: len(families)], axs.flat[len(families):]
    known = diverged_any = propagated = marked = below_any = prop_diverged_any = False
    # The ratios reach 1.9e3 (a priori) on this frame, so a 0.5-300 window drew the interesting half of the curve
    # off the top. The window is fitted to what is there, with a floor of 300 so a tight frame still shows the
    # decade above "tight".
    top = max((c["bound"][k] / c["w2"] for c in kept
               for k in ("B", "B_exact_context", "B_propagated") if c["bound"].get(k) is not None), default=100.0)
    top = min(max(top * 3, 300.0), 1e5)        # capped so the 1-10 band, where the claim lives, keeps its room
    for ax, f in zip(panels, families, strict=True):
        cs = sorted((c for c in kept if c["family"] == f), key=lambda c: c["du_norm"])
        x, color = [c["du_norm"] for c in cs], FAMILY_COLOR[f]
        ax.axhline(1.0, color=FAINT, lw=0.9)
        ax.axhline(10.0, color=FAINT, lw=0.8, alpha=0.6)
        for key, style, mark in (("B", BOUND_STYLE, BOUND_MARK), ("B_exact_context", KNOWN_STYLE, KNOWN_MARK),
                                 ("B_propagated", PROP_STYLE, PROP_MARK)):
            y = [c["bound"].get(key) / c["w2"]
                 if c["bound"].get(key) is not None
                 and not (key == "B_exact_context" and c["bound"].get("exact_context_resolved") is False) else np.nan
                 for c in cs]
            # Each curve on its own finite x-subset (a ratio between two nans would draw no segment at all),
            # marked only where it is sparse, as plot_families does.
            xr = [v for v, r in zip(x, y, strict=True) if r == r]
            yr = [r for r in y if r == r]
            if not xr:
                continue
            known |= key == "B_exact_context"
            propagated |= key == "B_propagated"
            ax.plot(xr, yr, **HALO)
            ax.plot(xr, yr, color=color, **style)
            if sparse(xr, x):
                marked = True
                ax.plot(xr, yr, ls="", marker=FAMILY_MARKER.get(f, "o"), color=color,
                        zorder=style["zorder"] + 0.5, **mark)
            # A ratio under 1 is only possible because the measured W2 carries float32 noise (every such point on
            # spatial_t0_step20 is within 0.72 of its direction's floor): drawn hollow so it is not read as tight.
            if below := [(v, r) for v, r in zip(xr, yr, strict=True) if r < 1]:
                below_any = True
                ax.plot(*zip(*below, strict=True), ls="", marker=FAMILY_MARKER.get(f, "o"), mfc="white", mec=color,
                        mew=0.7, ms=3.2, zorder=style["zorder"] + 1)
        # A diverged envelope is marked inside the panel, one row per series: eq. 41 open, direction kept filled.
        if xd := [v for v, c in zip(x, cs, strict=True) if diverged(c)]:
            diverged_any = True
            ax.plot(xd, [top / 2.2] * len(xd), color=color, mec=color, **DIVERGED_STYLE)
        if xq := [v for v, c in zip(x, cs, strict=True) if prop_diverged(c)]:
            prop_diverged_any = True
            ax.plot(xq, [top / 7] * len(xq), color=color, mec=color, **PROP_DIVERGED_STYLE)
        ax.set_yscale("log")
        ax.set_ylim(0.5, top)
        ax.set_yticks([t for t in (1, 10, 100, 1e3, 1e4, 1e5) if t <= top])
        # plain numbers up to 100, exponents above (as direction_gap does), so "1" and "10" -- where the claim
        # lives -- stay readable while the axis still reaches the 1.9e3 the a priori bound gets to. The axis stays
        # LOG on purpose: the measured-Delta-c ratios span 1.00-7.9 across the families, and on a linear axis all
        # of them collapse onto the baseline, so "tight to 0.1%" and "8x loose" become indistinguishable. The
        # floor is 0.5: a bound is >= the true W2, and only the measurement's float32 noise puts a ratio below 1.
        ax.yaxis.set_major_formatter(FuncFormatter(
            lambda v, _: f"{v:g}" if v <= 100 else f"$10^{{{int(round(np.log10(v)))}}}$"))
        du_axis(ax)
        ax.set_xlabel(DU, fontsize=6.8, labelpad=1.5)
        ax.set_title(PANEL_TITLE[f], fontsize=6.6, pad=2.5, color=INK)
        ax.grid(alpha=0.6, color=GRID, lw=0.5)
        ax.tick_params(length=2, width=0.5, pad=1.5, labelsize=6.3)
    for row in axs:
        row[0].set_ylabel(r"bound / measured $W_2$", fontsize=7)
    legend_mark = dict(marker="o") if marked else {}
    handles = [Line2D([], [], color=MUTED, **legend_mark, **BOUND_MARK, **BOUND_STYLE)]
    labels = [bound_label([c for c in kept if c["family"] in families]) + (OPERATOR_SUFFIX * propagated)]
    if propagated:
        handles.append(Line2D([], [], color=MUTED, **legend_mark, **PROP_MARK, **PROP_STYLE))
        labels.append(PROPAGATED_LABEL)
    if known:
        handles.append(Line2D([], [], color=MUTED, **legend_mark, **KNOWN_MARK, **KNOWN_STYLE))
        labels.append(KNOWN_LABEL)
    if below_any:
        handles.append(Line2D([], [], ls="", marker="o", mfc="white", mec=MUTED, mew=0.7, ms=3.2))
        labels.append(BELOW_LABEL)
    if diverged_any:
        handles.append(Line2D([], [], color=MUTED, mec=MUTED, **DIVERGED_STYLE))
        labels.append(DIVERGED_LABEL)
    if prop_diverged_any:
        handles.append(Line2D([], [], color=MUTED, mec=MUTED, **PROP_DIVERGED_STYLE))
        labels.append(PROP_DIVERGED_LABEL)
    # the reference lines at 1 and 10 are labelled by the y ticks themselves; the caption names them
    for ax in spare:
        ax.set_axis_off()
    if len(spare):
        spare[0].legend(handles, labels, loc="center left", fontsize=6.2, handlelength=HANDLE, handletextpad=0.6,
                        borderaxespad=0.0, bbox_to_anchor=(-0.08, 0.5))
    else:
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4 if len(labels) <= 4 else 2,
                   fontsize=6.2, columnspacing=1.6, handlelength=HANDLE, borderaxespad=0.1)
    save(fig, out, name, tight=False)


def plot_observation(conditions, floor, out, prediction=False, families=MAIN_SCALE, name=None, logy=True,
                     floors=None):
    """prediction: every curvature constant set to 0, so the two curves are the first-order predictions of W2 (row 0
    with Delta c-hat, row 1 with the true Delta c) rather than bounds; the gap between this figure and the bound
    figure is what the curvature terms cost, the gap to W2 what the linearization misses."""
    name = name or "perturbation_scaling_observation" + ("_prediction" if prediction else "")
    plot_families(conditions, floor, out, name, families, lambda c: c["du_norm"], shared_x=True,
                  prediction=prediction, logy=logy, floors=floors)
