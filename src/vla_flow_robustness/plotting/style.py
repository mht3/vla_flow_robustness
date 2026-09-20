"""House style of the paper figures: drawn at the ICLR text width so fonts print at their true size."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEXTW = 5.5
INK, MUTED, GRID, FAINT = "#0b0b0b", "#52514e", "#e4e3df", "#8a8984"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
MAGENTA, PURPLE = "#d6409f", "#4a3aa7"
FAMILY_COLOR = {"brightness": BLUE, "noise": ORANGE, "wrist_yaw": AQUA, "patch_worst": MAGENTA,
                "patch_random": PURPLE}
FAMILY_LABEL = {"brightness": "brightness", "noise": "pixel noise", "wrist_yaw": "wrist camera yaw",
                "patch_worst": "worst patch, worst direction", "patch_random": "random patch, worst direction"}
FAMILY_MARKER = {"brightness": "o", "noise": "s", "wrist_yaw": "^", "patch_worst": "D", "patch_random": "v"}
CLEAN_DOT, PERTURBED_DOT = "#2b6cb0", "#c0504d"
ARROW_COLOR = {"brightness": BLUE, "noise": ORANGE, "wrist_yaw": "#4a3aa7"}


def use_style(font_size=8.0, line_width=0.8, edge=MUTED):
    plt.rcdefaults()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": font_size, "axes.edgecolor": edge,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "axes.linewidth": line_width, "pdf.fonttype": 42, "lines.linewidth": 1.6})


def save(fig, out, name, tight=True):
    kw = {"bbox_inches": "tight", "pad_inches": 0.02} if tight else {}
    fig.savefig(out / f"{name}.pdf", **kw)
    fig.savefig(out / f"{name}.png", dpi=200, **kw)
    plt.close(fig)
