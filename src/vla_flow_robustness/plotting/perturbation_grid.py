"""What the perturbation classes look like at two magnitudes: a 6 x 3 grid of the policy's input image.

Columns are the six perturbation classes of style.MAIN_SCALE; rows are the clean frame and the two sizes
||Delta o|| = 50 and 100. One figure per camera, because a class that is obvious on the wrist image can be
invisible on the agent view and the other way round. This is a reference figure for the paper's Section 4.1 -- it
carries no measurement, only the inputs the rest of the study perturbs.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.transforms import offset_copy

from .style import INK, MUTED, TEXTW, save, use_style

FAMILIES = ("brightness", "noise", "contrast", "zoom", "gaussian_blur", "saturation")
TITLE = {"brightness": "brightness", "noise": "pixel noise", "contrast": "contrast", "zoom": "zoom",
         "gaussian_blur": "Gaussian blur", "saturation": "saturation", "patch_random": "random patch",
         "patch_worst": "worst patch"}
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


def num(v):
    """Three figures, plain decimals past 1000 too."""
    return f"{v:.0f}" if v >= 1000 else f"{v:.3g}"


def number_lines(m):
    """The title lines of one perturbed input: ||Delta c||_F, and where m has them the measured W2 of the executed
    chunk and Theorem 1's bound B on it."""
    lines = [f"$\\|\\Delta c\\|_F = {num(m['dc_fro'])}$"]
    if "w2" in m:
        b = m.get("bound")
        lines += [f"measured $W_2 = {num(m['w2'])}$",
                  "Thm. 1: diverged" if b == float("inf") else "Thm. 1: --" if b is None
                  else f"Thm. 1 $\\leq {num(b)}$"]
    return lines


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



def plot_pair(images, meta, cids, out, name, cameras=("agentview", "wrist")):
    """Conditions of run_context_shift up close: rows the cameras, columns the clean input and then each of `cids`
    (cs_<family>_<k>, the exact image behind that point of every context figure), each perturbed image tagged with
    its ||Delta o||_2 and titled with its family and measured ||Delta c||_F, and where meta has them the measured
    W2 of the executed chunk and Theorem 1's bound B on it."""
    cids = [cids] if isinstance(cids, str) else list(cids)
    cols = 1 + len(cids)
    numbers = any("w2" in meta[c] for c in cids)
    width = TEXTW * min(1.0, 0.31 * cols)
    image_h = width * len(cameras) / cols * 1.03
    title_h = 0.46 if numbers else 0.2                       # inches: three title lines, or one
    use_style(7.5, 0.7)
    fig, axs = plt.subplots(len(cameras), cols, figsize=(width, image_h + title_h),
                            gridspec_kw=dict(wspace=0.04, hspace=0.05), squeeze=False)
    fig.subplots_adjust(left=0.1 * 2 / cols, right=0.995, top=1 - title_h / (image_h + title_h), bottom=0.005)
    for i, camera in enumerate(cameras):
        for j, key in enumerate([f"clean__{camera}"] + [f"{c}__{camera}" for c in cids]):
            ax = axs[i, j]
            ax.imshow(images[key], interpolation="nearest")
            if j:
                du = meta[cids[j - 1]]["du_norm"]
                ax.text(0.04, 0.04, f"$\\|\\Delta o\\|_2 = {du:.3g}$", transform=ax.transAxes, **DO_TAG)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.4)
                spine.set_color("#cccccc")
        axs[i, 0].set_ylabel(CAMERA_TITLE.get(camera, camera), fontsize=7, color=INK, labelpad=4)
    axs[0, 0].set_title("clean", fontsize=7, pad=3, color=INK)
    for j, c in enumerate(cids, 1):
        m = meta[c]
        lines = number_lines(m) if numbers else [f"{TITLE[m['family']]}, $\\|\\Delta c\\|_F = {m['dc_fro']:.3g}$"]
        axs[0, j].set_title("\n".join(lines), fontsize=6.0 if numbers else 7, pad=3, color=INK, linespacing=1.35)
    save(fig, out, name, tight=False)


def plot_object_patch(images, meta, cids, region, crop, out, name, camera="wrist"):
    """One camera up close for a patch perturbation (run_object_patch_examples): columns the clean input and each of
    `cids`, the full image on top and the crop `crop` = (r0, r1, c0, c1) below, the patch `region` [H, W] outlined
    (dashed) on the clean column. Images, region and crop are in display (upright) coordinates. Each perturbed input
    is tagged with its ||Delta o||_2 and titled as in plot_pair: ||Delta c||_F, and where meta has them the measured
    W2 and Theorem 1's B."""
    cols = 1 + len(cids)
    numbers = any("w2" in meta[c] for c in cids)
    image_h = TEXTW * 2 / cols * 1.03
    title_h = 0.46 if numbers else 0.2                       # inches: three title lines, or one
    r0, r1, c0, c1 = crop
    pr, pc = np.nonzero(region)
    use_style(7.5, 0.7)
    fig, axs = plt.subplots(2, cols, figsize=(TEXTW, image_h + title_h), gridspec_kw=dict(wspace=0.04, hspace=0.05),
                            squeeze=False)
    fig.subplots_adjust(left=0.1 * 2 / cols, right=0.995, top=1 - title_h / (image_h + title_h), bottom=0.005)
    for j, key in enumerate(["clean", *cids]):
        full, zoom = axs[0, j], axs[1, j]
        full.imshow(images[key], interpolation="nearest")
        zoom.imshow(images[key][r0:r1, c0:c1], interpolation="nearest", extent=(c0 - 0.5, c1 - 0.5, r1 - 0.5, r0 - 0.5))
        if j == 0:
            for ax in (full, zoom):
                ax.add_patch(Rectangle((pc.min() - 0.5, pr.min() - 0.5), pc.max() - pc.min() + 1,
                                       pr.max() - pr.min() + 1, fill=False, edgecolor="white", linewidth=0.6,
                                       linestyle=(0, (2, 1.5))))
            full.set_title("clean", fontsize=7, pad=3, color=INK)
        else:
            full.text(0.04, 0.04, f"$\\|\\Delta o\\|_2 = {meta[key]['du_norm']:.3g}$", transform=full.transAxes,
                      **DO_TAG)
            full.set_title("\n".join(number_lines(meta[key])), fontsize=6.0 if numbers else 7, pad=3, color=INK,
                           linespacing=1.35)
        for ax in (full, zoom):
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.4)
                spine.set_color("#cccccc")
    axs[0, 0].set_ylabel(CAMERA_TITLE.get(camera, camera), fontsize=7, color=INK, labelpad=4)
    axs[1, 0].set_ylabel("object, close up", fontsize=7, color=INK, labelpad=4)
    save(fig, out, name, tight=False)


OP_LABEL = {"noise": "patch\nnoise", "blur": "patch\nblur", "brightness": "patch\nbrightness",
            "contrast": "patch\ncontrast", "saturation": "patch\nsaturation", "warp": "patch\nlocal warp",
            "global_brightness": "brightness\n(whole image)", "global_contrast": "contrast\n(whole image)"}


def plot_patch_ops(images, meta, ops, targets, region, crop, out, name, camera="wrist", peaks=None):
    """Operators on one patch, and global ones on the whole image (run_object_patch_ops_examples): a column per
    operator, rows the clean input and each target ||Delta c||_F. A global_ operator's column shows the whole camera
    image; a patch operator's column shows the patch up close (`crop` = (r0, r1, c0, c1)), outlined white and dashed in
    every panel. A target out of the operator's reach is an empty panel that says so, with the operator's largest
    ||Delta c||_F (`peaks`). Keys: "clean" and "<op>_dc<target>"; display coordinates."""
    rows = 1 + len(targets)
    title_h, left = 0.3, 0.07
    panel = TEXTW * (1 - left - 0.005) / len(ops)
    height = panel * rows * 1.02 + title_h
    r0, r1, c0, c1 = crop
    pr, pc = np.nonzero(region)
    use_style(7.5, 0.7)
    fig, axs = plt.subplots(rows, len(ops), figsize=(TEXTW, height), gridspec_kw=dict(wspace=0.04, hspace=0.04),
                            squeeze=False)
    fig.subplots_adjust(left=left, right=0.995, top=1 - title_h / height, bottom=0.003)
    for j, op in enumerate(ops):
        whole = op.startswith("global_")
        for i, key in enumerate(["clean", *(f"{op}_dc{t:g}" for t in targets)]):
            ax = axs[i, j]
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.4)
                spine.set_color("#cccccc")
            if key not in images:
                reach = "" if peaks is None else f"\n(largest $\\|\\Delta c\\|_F$\n$\\approx {peaks[op]:.0f}$)"
                ax.text(0.5, 0.5, "out of reach" + reach, transform=ax.transAxes, ha="center", va="center",
                        fontsize=5.8, color=MUTED, linespacing=1.3)
                continue
            if whole:
                ax.imshow(images[key], interpolation="nearest")
                continue
            ax.imshow(images[key][r0:r1, c0:c1], interpolation="nearest",
                      extent=(c0 - 0.5, c1 - 0.5, r1 - 0.5, r0 - 0.5))
            ax.add_patch(Rectangle((pc.min() - 0.5, pr.min() - 0.5), pc.max() - pc.min() + 1, pr.max() - pr.min() + 1,
                                   fill=False, edgecolor="white", linewidth=0.7, linestyle=(0, (2.5, 1.5))))
        axs[0, j].set_title(OP_LABEL.get(op, op), fontsize=6.6, pad=3, color=INK, linespacing=1.25)
    for i, t in enumerate(["clean", *(f"$\\|\\Delta c\\|_F \\approx {t:g}$" for t in targets)]):
        axs[i, 0].set_ylabel(t, fontsize=6.8, color=INK, labelpad=4)
    save(fig, out, name, tight=False)


OP_TITLE = {"clean": "Clean", "global_brightness": "Brightness", "global_contrast": "Contrast", "noise": "Patch\nNoise",
            "blur": "Patch\nBlur", "saturation": "Patch\nSaturation", "warp": "Patch\nWarp"}


def patch_window(region, zoom):
    """(r0, r1, c0, c1) pixel edges of the close-up: a square `zoom` times smaller than the image, centred on the
    patch `region` [H, W] and moved inside the image where the patch is nearer its border than half the square."""
    side, half = region.shape[0], region.shape[0] / zoom / 2
    out = []
    for where in np.nonzero(region):
        centre = min(max((where.min() + where.max() + 1) / 2, half), side - half)
        out += [centre - half, centre + half]
    return tuple(out)


def patch_panel(ax, image, region=None, zoom=None):
    """One panel of the patch-ops figures: the whole `image`, or with `zoom` the close-up about the patch `region`
    (patch_window); a given `region` is drawn dashed white over a faint dark line, to hold on pale wood."""
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.4)
        spine.set_color("#cccccc")
    # the whole image embeds its own 224 px ("none"); a close-up's ~90 px are drawn as square blocks at the figure's
    # 600 dpi ("nearest"), where a viewer would smooth them if embedded as they are
    ax.imshow(image, interpolation="none" if zoom is None else "nearest")
    if zoom is not None:
        r0, r1, c0, c1 = patch_window(region, zoom)
        ax.set_xlim(c0 - 0.5, c1 - 0.5)
        ax.set_ylim(r1 - 0.5, r0 - 0.5)
    if region is not None:
        pr, pc = np.nonzero(region)
        corner, w, h = (pc.min() - 0.5, pr.min() - 0.5), pc.max() - pc.min() + 1, pr.max() - pr.min() + 1
        ax.add_patch(Rectangle(corner, w, h, fill=False, edgecolor="black", linewidth=1.1, alpha=0.45))
        ax.add_patch(Rectangle(corner, w, h, fill=False, edgecolor="white", linewidth=0.7, linestyle=(0, (2.5, 1.5))))


def op_panel(ax, col, image, regions, zoom):
    """patch_panel for column `col` of the patch-ops figures: a global_ operator's whole image, the clean one with its
    patch, a patch operator's close-up."""
    whole = col == "clean" or col.startswith("global_")
    patch_panel(ax, image, None if col.startswith("global_") else regions[col], None if whole else zoom)


def column_titles(fig, axes, titles, font):
    """Each title over its axes a line at a time, on fixed baselines: set_title lowers a two-line title whose last line
    has a descender (Warp)."""
    for ax, title in zip(axes, titles, strict=True):
        for k, line in enumerate(reversed(title.split("\n"))):
            ax.text(0.5, 1, line, ha="center", va="baseline", fontsize=font, color=INK,
                    transform=offset_copy(ax.transAxes, fig=fig, y=4 + 1.2 * font * k, units="points"))


def plot_patch_ops_tasks(tasks, ops, out, name, zoom=2.5, font=8.0):
    """plot_patch_ops at one level across tasks: a row per task, its clean input and then each operator's input.
    `tasks` is a list of (row label, images, regions): images["clean"] and images[<op>], and regions["clean"] and
    regions[<op>] the patch [H, W] each is drawn with, in display coordinates. The clean and global_ columns show the
    whole camera image, the clean one with its patch dashed; a patch operator's column shows its patch dashed, up close
    at `zoom` about the patch (patch_window). The level, the patch size and the zoom go in the caption."""
    columns = ["clean", *ops]
    header_h, left, right = 0.34, 0.09, 0.995
    panel = TEXTW * (right - left) / (len(columns) + 0.03 * (len(columns) - 1))
    height = header_h + panel * len(tasks) * 1.03
    use_style(font, 0.7)
    plt.rcParams["savefig.dpi"] = 600
    fig, axs = plt.subplots(len(tasks), len(columns), figsize=(TEXTW, height),
                            gridspec_kw=dict(wspace=0.03, hspace=0.03), squeeze=False)
    fig.subplots_adjust(left=left, right=right, top=1 - header_h / height, bottom=0.003)
    for i, (label, images, regions) in enumerate(tasks):
        for j, col in enumerate(columns):
            op_panel(axs[i, j], col, images[col], regions, zoom)
        axs[i, 0].set_ylabel(label, fontsize=font, color=INK, labelpad=4, linespacing=1.2)
    column_titles(fig, axs[0], [OP_TITLE.get(c, c) for c in columns], font)
    save(fig, out, name, tight=False)


def plot_patch_ops_levels(tasks, ops, levels, out, name, zoom=2.5, font=8.0, level_font=7.0):
    """plot_patch_ops_tasks at several levels in one figure: per task a block of a row per level, the clean input
    once at twice the size spanning the block (no patch marker), and each row's ||Delta c||_F left of its first
    operator. `tasks` is as plot_patch_ops_tasks takes it, but images[<op>] a dict level -> image."""
    columns = ["clean", None, *ops]                      # None: the gap that holds the level labels
    ratios = [len(levels), 0.28, *[1] * len(ops)]
    header_h, left, right, block_gap = 0.34, 0.075, 0.995, 0.09
    panel = TEXTW * (right - left) / (sum(ratios) + 0.03 * (len(ratios) - 1))
    block = panel * len(levels) * 1.03
    height = header_h + block * len(tasks) + block_gap * (len(tasks) - 1)
    use_style(font, 0.7)
    plt.rcParams["savefig.dpi"] = 600
    fig = plt.figure(figsize=(TEXTW, height))
    outer = fig.add_gridspec(len(tasks), 1, left=left, right=right, top=1 - header_h / height, bottom=0.002,
                             hspace=block_gap / block)
    for i, (label, images, regions) in enumerate(tasks):
        grid = outer[i].subgridspec(len(levels), len(columns), width_ratios=ratios, wspace=0.03, hspace=0.03)
        clean = fig.add_subplot(grid[:, 0])
        patch_panel(clean, images["clean"])                  # unmarked: the close-ups show where the patch is
        clean.set_ylabel(label, fontsize=font, color=INK, labelpad=4, linespacing=1.3)
        rows = [[fig.add_subplot(grid[r, j]) for j in range(2, len(columns))] for r in range(len(levels))]
        for r, level in enumerate(levels):
            for ax, col in zip(rows[r], ops, strict=True):
                op_panel(ax, col, images[col][level], regions, zoom)
            rows[r][0].set_ylabel(f"$\\|\\Delta c\\|_F = {level:g}$", fontsize=level_font, color=INK, labelpad=3)
        if i == 0:
            column_titles(fig, [clean, *rows[0]], [OP_TITLE.get(c, c) for c in ["clean", *ops]], font)
    save(fig, out, name, tight=False)
