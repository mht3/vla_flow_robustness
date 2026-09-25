"""What the perturbation classes look like at two magnitudes: a 6 x 3 grid of the policy's input image.

Columns are the six perturbation classes of style.MAIN_SCALE; rows are the clean frame and the two sizes
||Delta o|| = 50 and 100. One figure per camera, because a class that is obvious on the wrist image can be
invisible on the agent view and the other way round. This is a reference figure for the paper's Section 4.1 -- it
carries no measurement, only the inputs the rest of the study perturbs.
"""

import matplotlib.pyplot as plt

from .style import INK, TEXTW, save, use_style

FAMILIES = ("brightness", "noise", "contrast", "zoom", "gaussian_blur", "saturation")
TITLE = {"brightness": "brightness", "noise": "pixel noise", "contrast": "contrast", "zoom": "zoom",
         "gaussian_blur": "Gaussian blur", "saturation": "saturation"}
CAMERA_TITLE = {"agentview": "agent view", "wrist": "wrist camera"}
SIZES = (50.0, 100.0)


def row_label(size, meta, family):
    """The row's left-hand label: the nominal size, and the achieved one when the clip shortened it."""
    got = meta.get(f"ray_{family}_{size:g}", {}).get("du_norm")
    if got is not None and abs(got - size) / size > 0.02:
        return f"$\\|\\Delta o\\|_2 = {size:g}$\n(achieved {got:.0f})"
    return f"$\\|\\Delta o\\|_2 = {size:g}$"


def plot(images, meta, out, camera, families=FAMILIES, sizes=SIZES, name=None):
    """One camera's grid. `images` is the examples.npz dict, `meta` the examples.json dict."""
    clean_key = f"clean__{camera}"
    if clean_key not in images:
        return
    use_style(7.5, 0.7)
    rows, cols = 1 + len(sizes), len(families)
    fig, axs = plt.subplots(rows, cols, figsize=(TEXTW, TEXTW * rows / cols * 1.08),
                            gridspec_kw=dict(wspace=0.04, hspace=0.04))
    fig.subplots_adjust(left=0.085, right=0.995, top=0.885, bottom=0.005)

    for j, family in enumerate(families):
        axs[0, j].set_title(TITLE[family], fontsize=7, pad=3, color=INK)
        for i, size in enumerate((None, *sizes)):
            ax = axs[i, j]
            key = clean_key if size is None else f"ray_{family}_{size:g}__{camera}"
            if key in images:
                ax.imshow(images[key], interpolation="nearest")
            else:                                   # a size the family never reached: leave the cell empty
                ax.set_facecolor("#f2f2f2")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.4)
                spine.set_color("#cccccc")

    axs[0, 0].set_ylabel("clean", fontsize=7, color=INK, labelpad=4)
    for i, size in enumerate(sizes, start=1):
        axs[i, 0].set_ylabel(row_label(size, meta, families[0]), fontsize=7, color=INK, labelpad=4)

    fig.suptitle(CAMERA_TITLE.get(camera, camera), fontsize=8.5, color=INK, y=0.975)
    save(fig, out, name or f"perturbation_grid_{camera}")


def plot_all(images, meta, out, cameras=("agentview", "wrist"), **kw):
    for camera in cameras:
        plot(images, meta, out, camera, **kw)


DO_TAG = dict(fontsize=5.2, color="white", ha="left", va="bottom",
              bbox=dict(boxstyle="round,pad=0.18", fc="black", alpha=0.5, lw=0))


def plot_context(images, meta, out, camera, families=FAMILIES, ks=(27, 29), name=None):
    """The context-magnitude twin of `plot`: rows are the clean frame and the matched grid points `ks` of
    run_context_shift (one ||Delta c||_F per row, shared by the six families to within a fraction of a percent), from
    run_context_examples' images and meta, each perturbed image tagged with the ||Delta o||_2 that gives its row's
    ||Delta c||_F. No suptitle; the camera and the levels go in the caption."""
    clean_key = f"clean__{camera}"
    if clean_key not in images:
        return
    use_style(7.5, 0.7)
    rows, cols = 1 + len(ks), len(families)
    fig, axs = plt.subplots(rows, cols, figsize=(TEXTW, TEXTW * rows / cols * 1.02),
                            gridspec_kw=dict(wspace=0.04, hspace=0.04))
    fig.subplots_adjust(left=0.1, right=0.995, top=0.93, bottom=0.005)
    for j, family in enumerate(families):
        axs[0, j].set_title(TITLE[family], fontsize=7, pad=3, color=INK)
        for i, k in enumerate((None, *ks)):
            ax = axs[i, j]
            key = clean_key if k is None else f"cs_{family}_{k:02d}__{camera}"
            if key in images:
                ax.imshow(images[key], interpolation="nearest")
                if k is not None:
                    du = meta[f"cs_{family}_{k:02d}"]["du_norm"]
                    ax.text(0.04, 0.04, f"$\\|\\Delta o\\|_2 = {du:.3g}$", transform=ax.transAxes, **DO_TAG)
            else:
                ax.set_facecolor("#f2f2f2")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.4)
                spine.set_color("#cccccc")
    axs[0, 0].set_ylabel("clean", fontsize=7, color=INK, labelpad=4)
    for i, k in enumerate(ks, start=1):
        level = next(m["target_dc"] for m in meta.values() if m["k"] == k)          # the matched level, as the tables
        axs[i, 0].set_ylabel(f"$\\|\\Delta c\\|_F \\approx {level:.0f}$", fontsize=7, color=INK, labelpad=4)
    save(fig, out, name or f"context_examples_{camera}")
