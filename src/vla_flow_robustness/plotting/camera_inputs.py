"""What the policy sees: the clean frame and four perturbation sizes (the policy's 224 x 224 inputs, upright)."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

from ..frame_analysis.conditions import CAMERA_INPUTS
from .style import FAMILY_COLOR, INK, TEXTW, save, use_style

HEAD = {"brightness": "brightness ×{level:g}", "noise": "pixel noise std {level:g}", "patch_worst": "worst patch",
        "patch_random": "random patch"}
CAMERAS = {"agentview": "agent view", "wrist": "wrist camera"}
ZOOM = 4                  # the zoom row shows ZOOM x ZOOM patches around the perturbed one
FRAME = "#c3c2b7"


def grid(rows):
    """A figure with a clean column and four perturbed columns, `rows` image rows, a two-line title band; the
    height per row keeps the image cells square at TEXTW."""
    h = 0.26 + 1.013 * rows
    fig = plt.figure(figsize=(TEXTW, h))
    gs = fig.add_gridspec(rows, 5, left=0.06, right=0.995, top=1 - 0.24 / h, bottom=0.005, wspace=0.03, hspace=0.03)
    return fig, gs


def finish(fig, out, name):
    for ax in fig.axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(True)
            side.set_color(FRAME)
            side.set_linewidth(0.5)
    save(fig, out, name, tight=False)


def title(ax, head, r, color):
    du = f"{r['du_norm']:.0f}" if r["du_norm"] >= 10 else f"{r['du_norm']:.2g}"
    ax.set_title(f"{head}\n" + r"$\|\Delta o\|$" + f" {du},  " + r"$W_2$" + f" {r['w2']:.2f}", fontsize=6.0,
                 color=color, pad=2)


def plot_family(family, conds, rows, images, out):
    fig, gs = grid(len(CAMERAS))
    for i, (cam, cam_label) in enumerate(CAMERAS.items()):
        ax = fig.add_subplot(gs[i, 0])
        ax.imshow(Image.open(images / f"clean_{cam}.png"))
        ax.set_ylabel(cam_label, fontsize=6.5, color=INK, labelpad=2)
        if i == 0:
            ax.set_title("clean\n", fontsize=6.0, color=INK, pad=2)
        for j, cond in enumerate(conds, start=1):
            ax = fig.add_subplot(gs[i, j])
            ax.imshow(Image.open(images / f"{cond['id']}_{cam}.png"))
            if i == 0:
                title(ax, HEAD[family].format(**cond), rows[cond["id"]], FAMILY_COLOR[family])
    finish(fig, out, f"camera_inputs_{family}")


def plot_patch(family, conds, rows, images, out):
    """The patch's camera with the patch outlined, and a nearest-neighbour zoom around it."""
    where = rows[conds[0]["id"]]["patch"]
    cam = list(CAMERAS)[where["camera"]]
    p, r = where["size"], where["row"]
    clean = np.asarray(Image.open(images / f"clean_{cam}.png"))
    width = clean.shape[1]
    x = width - where["col"] - p                 # the display image is the policy tensor mirrored left-right
    y0 = int(np.clip(r + p / 2 - ZOOM * p / 2, 0, clean.shape[0] - ZOOM * p))
    x0 = int(np.clip(x + p / 2 - ZOOM * p / 2, 0, width - ZOOM * p))
    fig, gs = grid(2)
    for j, cid in enumerate(["clean", *(c["id"] for c in conds)]):
        img = clean if cid == "clean" else np.asarray(Image.open(images / f"{cid}_{cam}.png"))
        top, zoom = fig.add_subplot(gs[0, j]), fig.add_subplot(gs[1, j])
        top.imshow(img)
        zoom.imshow(img[y0:y0 + ZOOM * p, x0:x0 + ZOOM * p], interpolation="nearest")
        for ax, (u, v) in ((top, (x, r)), (zoom, (x - x0, r - y0))):
            ax.add_patch(Rectangle((u - 0.5, v - 0.5), p, p, fill=False, ec=FAMILY_COLOR[family], lw=0.8))
        if cid == "clean":
            top.set_title("clean\n", fontsize=6.0, color=INK, pad=2)
            top.set_ylabel(CAMERAS[cam], fontsize=6.5, color=INK, labelpad=2)
            zoom.set_ylabel(f"zoom ×{width // (ZOOM * p)}", fontsize=6.5, color=INK, labelpad=2)
        else:
            title(top, HEAD[family], rows[cid], FAMILY_COLOR[family])
    finish(fig, out, f"camera_inputs_{family}")


def plot(perturbation_scale, images, out):
    use_style(7.5, 0.7)
    rows = {r["id"]: r for r in perturbation_scale["rows"]}
    for family, conds in CAMERA_INPUTS.items():
        if all(c["id"] in rows for c in conds):
            (plot_patch if family.startswith("patch") else plot_family)(family, conds, rows, images, out)
