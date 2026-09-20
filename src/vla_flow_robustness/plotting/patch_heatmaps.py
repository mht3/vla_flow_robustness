"""Appendix figure: the patch score s(R) over both cameras' 16 x 16 SigLIP grids on the clean images, the worst and
the random patch, and their worst directions v1.

Everything is drawn upright: the policy's image tensor is the upright render mirrored left-right, so columns flip.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle

from ..perturbations.patch_direction import PATCH
from .style import BLUE, INK, ORANGE, TEXTW, save, use_style

CAMERAS = ["agent view", "wrist camera"]
MARKS = {"worst": ORANGE, "random": BLUE}


def upright(image):
    """Policy image [3, H, W] in [-1, 1] -> displayable [H, W, 3] in [0, 1], upright."""
    return np.clip((image.transpose(1, 2, 0)[:, ::-1] + 1) / 2, 0, 1)


def pattern(v):
    """v1 [3, P, P] -> an upright RGB swatch: 0.5 gray is zero, scaled by the global max |v|."""
    return upright(v / np.abs(v).max())


def mark(ax, data, which, size):
    row, col = int(data[f"{which}_row"]), size - int(data[f"{which}_col"]) - PATCH
    ax.add_patch(Rectangle((col - 0.5, row - 0.5), PATCH, PATCH, fill=False, lw=1.2, ec=MARKS[which]))


def plot(data, out):
    use_style(7.0, 0.6)
    score, images = data["score"], data["images"]
    size = images.shape[-1]
    extent = (-0.5, size - 0.5, size - 0.5, -0.5)
    fig = plt.figure(figsize=(TEXTW, 3.75))
    top = fig.add_gridspec(1, 3, left=0.01, right=0.9, top=0.94, bottom=0.37, width_ratios=[1, 1, 0.045],
                           wspace=0.05)
    for cam, label in enumerate(CAMERAS):
        ax = fig.add_subplot(top[0, cam])
        ax.imshow(upright(images[cam]).mean(-1), cmap="gray", vmin=0, vmax=1, extent=extent)
        heat = ax.imshow(score[cam][:, ::-1], cmap="magma", norm=LogNorm(score.min(), score.max()), alpha=0.6,
                         interpolation="nearest", extent=extent)
        for which in MARKS:
            if int(data[f"{which}_camera"]) == cam:
                mark(ax, data, which, size)
        ax.set_title(label, color=INK, pad=3)
        ax.set_axis_off()
    fig.colorbar(heat, cax=fig.add_subplot(top[0, 2])).set_label(r"patch score $s(R)$", color=INK)

    bottom = fig.add_gridspec(1, 4, left=0.08, right=0.84, top=0.25, bottom=0.01, wspace=0.25)
    for i, which in enumerate(MARKS):
        cam, row, col = (int(data[f"{which}_{k}"]) for k in ("camera", "row", "col"))
        panels = [(upright(images[cam][:, row:row + PATCH, col:col + PATCH]),
                   f"{which} patch, {CAMERAS[cam]}\n$s(R)$ = {float(data[f'{which}_score']):.3g}"),
                  (pattern(data[f"{which}_v"]), "its $v_1$\n")]
        for j, (img, title) in enumerate(panels):
            ax = fig.add_subplot(bottom[0, 2 * i + j])
            ax.imshow(img, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for side in ax.spines.values():
                side.set_visible(True)
                side.set_color(MARKS[which])
                side.set_linewidth(1.2)
            ax.set_title(title, color=INK, pad=2, fontsize=6.5)
    save(fig, out, "patch_heatmaps", tight=False)
