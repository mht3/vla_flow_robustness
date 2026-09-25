"""House style of the paper figures: drawn at the ICLR text width so fonts print at their true size."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

TEXTW = 5.5
OVERWIDE = 0.15     # how far past TEXTW a figure may be trimmed back before it is left alone
INK, MUTED, GRID, FAINT = "#0b0b0b", "#52514e", "#e4e3df", "#8a8984"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
MAGENTA, PURPLE = "#d6409f", "#4a3aa7"
FAMILY_COLOR = {"brightness": BLUE, "noise": ORANGE, "wrist_yaw": AQUA, "patch_worst": MAGENTA,
                "patch_random": "#1c5cab"}
FAMILY_LABEL = {"brightness": "brightness", "noise": "pixel noise", "wrist_yaw": "wrist camera yaw",
                "patch_worst": "worst patch, worst direction", "patch_random": "random patch, worst direction"}
FAMILY_MARKER = {"brightness": "o", "noise": "s", "wrist_yaw": "^", "patch_worst": "D", "patch_random": "v"}
for _f, _name in (("brightness", "brightness direction"), ("noise", "pixel-noise direction"),
                  ("wrist_yaw", "wrist-yaw direction")):       # the common-scale rays of perturbations/image_direction
    FAMILY_COLOR[f"ray_{_f}"], FAMILY_MARKER[f"ray_{_f}"] = FAMILY_COLOR[_f], FAMILY_MARKER[_f]
    FAMILY_LABEL[f"ray_{_f}"] = _name
for _f, _color, _marker, _name in (("ray_contrast", PURPLE, "o", "contrast direction"),
                                   ("ray_zoom", "#eda100", "D", "zoom direction"),
                                   ("ray_gaussian_blur", "#008300", "v", "Gaussian-blur direction"),
                                   ("ray_hue", "#e87ba4", "s", "hue direction"),
                                   ("ray_saturation", "#e34948", "^", "saturation direction")):
    FAMILY_COLOR[_f], FAMILY_MARKER[_f], FAMILY_LABEL[_f] = _color, _marker, _name
PANEL_TITLE = {**FAMILY_LABEL, "patch_worst": "worst patch", "patch_random": "random patch"}   # for narrow panels
# The main paper's six families, in panel order; their colours pass every check of the dataviz palette validator in
# this order (blue, orange, violet, yellow, green, red). The rest go to the appendix.
MAIN_SCALE = ("ray_brightness", "ray_noise", "ray_contrast", "ray_zoom", "ray_gaussian_blur", "ray_saturation")
APPENDIX_SCALE = ("patch_worst", "patch_random", "ray_hue", "ray_wrist_yaw")
COMMON_SCALE = MAIN_SCALE + APPENDIX_SCALE       # every family measured on the common ||Delta o|| axis
DU_SMALL, DU_MAX = 1e-2, 250     # every ||Delta o|| axis: log, 1e-2, 1e-1, 0.2, ..., 250, the same in every panel
CLEAN_DOT, PERTURBED_DOT = "#2b6cb0", "#c0504d"
ARROW_COLOR = {"brightness": BLUE, "noise": ORANGE, "wrist_yaw": "#4a3aa7"}

# W2 between two independent clean samples of the run's size: the sampling noise of an UNPAIRED estimate, which in 70
# dimensions is about the width of the clean cloud; the shared-noise measurement resolves shifts far below it
CLEAN_BASELINE = r"unpaired $W_2(P, P)$"

# THE TWO FLOORS, and which one a figure is actually limited by.
#
# CLEAN_BASELINE (flow_steps.json["floor"], 0.379 on spatial_t0) is the noise of an UNPAIRED comparison. It is NOT
# the resolution of these measurements: 223 of that frame's 284 conditions sit at or below it, because the
# shared-noise pairing removes exactly that variance. Drawn alone it invites the reading that every dot under it
# is noise, which is wrong.
#
# RESOLUTION_FLOOR (flow_steps.json["floors"][family][row], ~5e-6) is the float32 floor of the run along one
# direction, measured by the family's own ||Delta o|| = 1e-4 control. THAT is what limits the dots, and a panel
# whose points sit within ten of it is not resolving the shift it claims to draw. Every ||Delta o|| figure draws
# both, and a marker inside ten floors (collect_figure_data's per-condition "resolved") is drawn hollow.
RESOLUTION_LABEL = r"float32 floor of this direction ($\times 10$)"
FLOOR_STYLE = dict(color=FAINT, lw=0.8, ls=(0, (1, 1.8)))
HOLLOW_LABEL = "hollow: within ten float32 floors (not resolved)"
RAY_OF = {"brightness": "ray_brightness", "noise": "ray_noise", "wrist_yaw": "ray_wrist_yaw"}


def resolution_floor(family, floors, row="0", margin=10.0):
    """`margin` times the float32 floor of `family`'s direction: the smallest shift the run resolves along it, as
    collect_figure_data measured it at ||Delta o|| = 1e-4. None where no control was run (an 8-bit operator takes
    its ray's control; a frame collected before the controls existed has none)."""
    entry = floors.get(family) or floors.get(RAY_OF.get(family, ""), {})
    v = (entry or {}).get(row) or (entry or {}).get("0") or (entry or {}).get("1")
    return margin * float(v) if v else None


def resolved(c):
    """Whether this condition's measured shift clears ten float32 floors of its own direction. None (unknown, no
    control) counts as resolved, so a frame without controls is not silently drawn all-hollow."""
    return c.get("resolved") is not False


def ramp(color, steps):
    """`steps` shades of one hue from light to full: the sequential encoding of an ordered quantity."""
    rgb = to_rgb(color)
    return [tuple(1 - t * (1 - c) for c in rgb) for t in [0.4 + 0.6 * i / max(steps - 1, 1) for i in range(steps)]]


def driver(conditions):
    """Which context drove the first-order term of the conditions drawn, "estimated" or "exact"; a figure may not
    mix the two, since they are different curves under one label."""
    contexts = {c["bound"]["context"] for c in conditions}
    if not contexts:                            # nothing drawn (a frame without a-priori runs of these families)
        return "estimated"
    if len(contexts) != 1:
        raise ValueError(f"the conditions drawn mix contexts {sorted(contexts)}; run run_apriori on all of them")
    return contexts.pop()


def violated(c, exact=False):
    """Whether the a posteriori check refuted a curvature constant the bound assumed on this condition (a measured
    eq. 56 ratio, or 2 ||e_c|| / ||Delta o||^2, more than the tolerance above the constant). The bound with the true
    Delta c has no backbone term, so M_VLM does not count against it; a ratio from a residual run that kept only the
    50 x 7 action block (executed_block_only) is recorded but never refutes. Recorded in the data, not drawn."""
    v = c["bound"].get("violations") or {}
    names = ("M_zz", "M_zc", "M_cc") if exact else ("M_zz", "M_zc", "M_cc", "M_VLM")
    return any(v.get(n) and v[n]["exceeded"] and not v[n].get("executed_block_only") for n in names)


def has_slack(conditions):
    """Whether any condition drawn carries a nonzero curvature term (or a diverged one)."""
    return any((c["bound"]["slack_context"] or 0) + (c["bound"]["slack_flow"] or 0) > 0
               or c["bound"]["slack_flow"] is None for c in conditions)


def bound_label(conditions):
    """What the dashed curve is. It is not called a bound while both slacks are zero, and never a certificate: the
    curvature constants behind the slacks are Hessian responses at the clean point along the perturbation's own
    directions, assumed to bound the segment (checked a posteriori), not proved over the neighbourhood."""
    estimated = driver(conditions) == "estimated"
    if has_slack(conditions):          # first-order term + the nonlinear terms bounded with the curvature constants
        return r"a priori $W_2$ bound" if estimated else r"$W_2$ bound, measured $\Delta c$"
    return r"a-priori first-order term $\hat B$" if estimated else r"first-order term with the exact $\Delta c$"


def first_order_label(conditions):
    """The first-order term alone, which carries no slack and so is never called a bound."""
    if driver(conditions) == "estimated":
        return r"first-order term of $B$ (row 0, $\widehat{\Delta c}=J_{\mathrm{VLM}}\Delta o$)"
    return r"first-order term (row 1, exact $\Delta c$)"


KNOWN_LABEL = r"$W_2$ bound, measured $\Delta c$"     # driven by the measured Delta c: no M_VLM term
# bound.B_propagated: T2 and the envelope carry the backbone remainder as a vector through the sampler, so no
# operator norm over the context. Where it is drawn, eq. 41's curve is labelled by what it charges instead.
PROPAGATED_LABEL = r"a priori $W_2$ bound, direction kept"
OPERATOR_SUFFIX = ", operator norms"            # eq. 41 as printed; the equation number belongs in the caption


def region_label(conditions):
    """The same distinction for the curve of Theorem 2: it turns a bound on W2 into a bound on Q(A_τ), and a
    prediction of W2 into a prediction."""
    estimated = driver(conditions) == "estimated"
    if has_slack(conditions):
        return r"Theorem 2 at the a priori $W_2$ bound $B$" + ("" if estimated else r" (measured $\Delta c$)")
    if estimated:
        return r"Theorem 2 at the a-priori first-order term $\hat B$ (a prediction)"
    return r"Theorem 2 at the first-order term with the exact $\Delta c$ (a prediction)"


def shown(c, top=250.0):
    """Whether a condition is drawn on the ||Delta o|| figures: its nominal size (theta; the achieved ||Delta o||
    differs by up to ~1%, and the clip to [-1, 1] shortens the largest sizes) is between DU_SMALL = 1e-2 and `top` =
    250. Every family starts at 1e-2, the
    smallest size at which every family's measured shift clears the float32 floor of the run (~2e-6 action units):
    brightness moves the actions least, 1-2e-6 at 1e-3, where its measured W2 is roundoff (4x the true shift on
    spatial_t0), while the a priori bound, a jvp, has no floor. Smaller sizes stay in the data."""
    return DU_SMALL * (1 - 1e-3) <= c["theta"] <= top


def du_axis(ax, lo=DU_SMALL, hi=DU_MAX, step=1):
    """A logarithmic ||Delta o|| (or physical level) axis from `lo` to `hi`, a tick at every `step`-th decade (2 in the
    narrow panels of the five-across figures, and on any axis spanning more than four decades)."""
    ax.set_xscale("log")
    ax.set_xlim(lo / 1.4, hi)
    if np.log10(hi / lo) > 4:
        step = max(step, 2)
    e = np.arange(np.ceil(np.log10(lo)), np.floor(np.log10(hi)) + 1, step)
    ax.set_xticks(10.0**e)
    ax.set_xticklabels([f"$10^{{{int(v)}}}$" for v in e])
    ax.minorticks_off()


def use_style(font_size=8.0, line_width=0.8, edge=MUTED):
    plt.rcdefaults()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": font_size, "axes.edgecolor": edge,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "axes.linewidth": line_width, "pdf.fonttype": 42, "lines.linewidth": 1.6})


def text_width_bbox(fig, pad=0.02):
    """The figure's ink box widened to exactly TEXTW, so a cropped figure still prints at the text width.

    bbox_inches="tight" crops to the ink, which leaves every figure a different width; included at \\textwidth they
    are then rescaled by different factors and the same font size prints differently from one figure to the next.
    """
    box = fig.get_tightbbox(fig.canvas.get_renderer()).padded(pad)
    slack = TEXTW - box.width
    if slack < -OVERWIDE:                           # too wide to trim without eating ink: leave it and let it show
        return box
    return Bbox.from_extents(box.x0 - slack / 2, box.y0, box.x1 + slack / 2, box.y1)


def save(fig, out, name, tight=True):
    fig.canvas.draw()
    if not tight:                       # the page is exactly the figure: a legend wider than it is clipped in print
        for legend in fig.legends:
            box = legend.get_window_extent()
            if box.x0 < fig.bbox.x0 - 1 or box.x1 > fig.bbox.x1 + 1:
                raise ValueError(f"{name}: the legend is {box.width / fig.dpi:.2f} in wide and leaves the figure")
    kw = {"bbox_inches": text_width_bbox(fig)} if tight else {}
    fig.savefig(out / f"{name}.pdf", **kw)                  # PDF only: the paper's figures (no PNG copies)
    plt.close(fig)
