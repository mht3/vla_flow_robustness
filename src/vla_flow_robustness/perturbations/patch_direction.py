"""Perturbations along a patch's worst Jacobian direction, applied to the policy's preprocessed images in [-1, 1].

A direction is {"camera": camera slot (0 agent view, 1 wrist), "row", "col": the patch's top-left pixel in the
policy's 224 x 224 image (mirrored left-right against the upright render), "v": unit-norm pattern [3, P, P]}.
Applied in float space, so sub-8-bit sizes survive. o' = clip(o + norm * v) stays a valid image: past
`unclipped_norm` the clip shortens the achieved ||Delta o|| below `norm` and bends it away from v, so runs record the
achieved size (frame_analysis.clouds.image_change).
"""

from dataclasses import replace

import numpy as np
import torch

PATCH = 14


def load_directions(path):
    """{"worst": direction, "random": direction} from the patch-Jacobian run (scripts/run_patch_jacobian)."""
    d = np.load(path)
    return {which: {"camera": int(d[f"{which}_camera"]), "row": int(d[f"{which}_row"]), "col": int(d[f"{which}_col"]),
                    "v": d[f"{which}_v"]} for which in ("worst", "random")}


def patch_view(image, direction):
    """The patch of a [B, 3, H, W] image that a direction acts on (a view)."""
    r, c = direction["row"], direction["col"]
    return image[:, :, r:r + PATCH, c:c + PATCH]


def unclipped_norm(o, direction):
    """The largest norm at which o + norm * v stays inside [-1, 1], so the achieved ||Delta o|| equals the norm."""
    x = patch_view(o.images[direction["camera"]], direction)[0].double().cpu().numpy()
    v = np.asarray(direction["v"], dtype=np.float64)
    room = np.where(v > 0, 1 - x, 1 + x)
    return float(np.min(room[v != 0] / np.abs(v[v != 0])))


def apply_direction(o, direction, norm):
    """o' = clip(o + norm * v) on one patch of one camera."""
    slot = direction["camera"]
    img = o.images[slot].clone()
    patch = patch_view(img, direction)
    patch.add_(torch.as_tensor(norm * direction["v"], dtype=img.dtype, device=img.device)).clamp_(-1, 1)
    images = list(o.images)
    images[slot] = img
    return replace(o, images=tuple(images))
