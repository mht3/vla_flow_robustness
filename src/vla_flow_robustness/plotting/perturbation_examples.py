"""What the sizes ||Delta o|| of the other figures look like: the policy's 224 x 224 input (upright) along every
common-scale direction, clean and at five coarse sizes, one row per perturbation class: the six families of the main
body (MAIN_ROWS: brightness, pixel noise, contrast, zoom, Gaussian blur, saturation) and the rest in the appendix.

The image operators change both cameras and are shown on the agent view; the wrist-camera yaw and the two
patch directions change the wrist camera, which their rows show. A patch covers 14 x 14 of the 224 x 224 pixels, so
its rows show a x1.5 nearest-neighbour zoom around the patch, outlined. Under each image: the achieved ||Delta o|| (the
clip to [-1, 1] shortens the largest steps, the patches' most) and what it stands for physically. A direction is its
reference change (brightness x1.1, noise std 0.05, wrist yaw 0.2 degrees) scaled to the size, so its level scales by
||Delta o|| / ||Delta o_ref||: exact for brightness and noise until the clip, and for wrist yaw a linear
extrapolation of the 0.2-degree secant, not a rotation, at large sizes (hence the ghosting). A patch has no physical
unit; its rows give the rms change of the patch's 14 x 14 x 3 values in 8-bit gray levels.
"""

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from .camera_inputs import FRAME
from .style import FAMILY_COLOR, INK, MUTED, TEXTW, save, use_style

MAIN_ROWS = {"ray_brightness": ("brightness", "agentview"), "ray_noise": ("pixel noise", "agentview"),
             "ray_contrast": ("contrast", "agentview"), "ray_zoom": ("zoom", "agentview"),
             "ray_gaussian_blur": ("Gaussian blur", "agentview"), "ray_saturation": ("saturation", "agentview")}
APPENDIX_ROWS = {"patch_worst": ("worst patch\n(zoom ×1.5)", None), "patch_random": ("random patch\n(zoom ×1.5)", None),
                 "ray_hue": ("hue", "agentview"), "ray_wrist_yaw": ("wrist yaw", "wrist")}
ROWS = {**MAIN_ROWS, **APPENDIX_ROWS}        # label, camera (None: the one it changes)
ZOOM = 1.5                # magnification of the patch rows: a 149-pixel window of the 224-pixel image
GRAY = 127.5              # 8-bit gray levels per unit of the policy's [-1, 1] pixels


# The unit each ray's reference level is in, as the label states it: a factor (brightness, contrast, zoom,
# saturation) reads as the percentage it changes by, the rest in their own units. A ray is its reference change
# scaled by ||Delta o|| / ||Delta o_ref||, so the level scales with it (exact until the clip; for the wrist yaw a
# linear extrapolation of the 0.2-degree secant, not a rotation).
UNIT = {"ray_brightness": ("factor", "brighter"), "ray_contrast": ("factor", "contrast"),
        "ray_zoom": ("factor", "zoom"), "ray_saturation": ("factor", "saturation"),
        "ray_noise": ("std", "std {:.2g}"), "ray_gaussian_blur": ("plain", "sigma {:.2g} px"),
        "ray_hue": ("plain", "hue {:.2g} turn"), "ray_wrist_yaw": ("plain", "≈{:.2g}°")}


def physical(m):
    """The physical level a condition stands for, as a short label."""
    if "reference" in m:
        ref, scale = m["reference"], m["level"] / m["reference"]["du_norm"]
        kind, text = UNIT.get(m["family"], ("plain", "{:.2g}"))
        if kind == "factor":                    # a factor of 1.1 at the reference size is +10% there
            return f"{100 * (ref['level'] - 1) * scale:+.2g}% {text}"
        return text.format(ref["level"] * scale)
    p = m["patch"]["size"]
    return f"{m['du_norm'] / (3 * p * p) ** 0.5 * GRAY:.2g} gray lvl rms"


def crop(img, patch):
    """A window 1/ZOOM of the image wide around the patch in the display image, which is the policy tensor mirrored
    left-right; returns the window and the patch's corner inside it."""
    p, r, width = patch["size"], patch["row"], img.shape[1]
    x = width - patch["col"] - p
    side = round(img.shape[0] / ZOOM)
    y0 = min(max(r + p // 2 - side // 2, 0), img.shape[0] - side)
    x0 = min(max(x + p // 2 - side // 2, 0), width - side)
    return img[y0:y0 + side, x0:x0 + side], (x - x0, r - y0)


def plot(images, meta, out, families=None, name="perturbation_examples"):
    """`families`: the rows to draw (MAIN_ROWS for the main body, APPENDIX_ROWS for the rest); every measured one by
    default."""
    use_style(7.5, 0.7)
    rows = [f for f in (families or ROWS) if any(m["family"] == f for m in meta.values())]
    if not rows:
        return
    h = 0.25 + 1.1 * len(rows)
    fig = plt.figure(figsize=(TEXTW, h))
    gs = fig.add_gridspec(len(rows), 6, left=0.1, right=0.995, top=0.995, bottom=0.25 / h, wspace=0.04, hspace=0.36)
    for i, family in enumerate(rows):
        label, cam = ROWS[family]
        cids = [cid for cid, m in meta.items() if m["family"] == family]
        cids.sort(key=lambda cid: meta[cid]["level"])
        cam = cam or meta[cids[0]]["camera"]
        patch = meta[cids[0]].get("patch")
        for j, cid in enumerate(["clean", *cids]):
            ax = fig.add_subplot(gs[i, j])
            img = images[f"{cid}__{cam}"]
            if patch is not None:
                img, (u, v) = crop(img, patch)
                ax.add_patch(Rectangle((u - 0.5, v - 0.5), patch["size"], patch["size"], fill=False,
                                       ec=FAMILY_COLOR[family], lw=0.8, clip_on=False))    # a patch at the image edge
            ax.imshow(img, interpolation="nearest" if patch is not None else "antialiased")
            ax.set_xticks([])
            ax.set_yticks([])
            for side in ax.spines.values():
                side.set_color(FRAME)
                side.set_linewidth(0.5)
            if j == 0:
                ax.set_ylabel(label, fontsize=6.5, color=INK, labelpad=2)
                ax.set_xlabel("clean", fontsize=6.0, color=MUTED, labelpad=1.5)
            else:
                du = meta[cid]["du_norm"]
                ax.set_xlabel(r"$\|\Delta o\|_2=$" + (f"{du:.0f}" if du >= 10 else f"{du:.2g}")
                              + f"\n{physical(meta[cid])}", fontsize=6.0, color=INK, labelpad=1.5)
    save(fig, out, name, tight=False)
