"""Local image operators on one square patch of one camera's policy image (preprocessed, [-1, 1], 224 x 224).

Each operator is applied to the image and only the patch is kept, so outside the patch o' = o. The strength of each:

    noise       ||Delta o|| before the clip along one fixed Gaussian pattern (object_patch.noise_direction)
    blur        sigma in pixels of a Gaussian blur of the whole image (reflect-padded), pasted into the patch
    brightness  p: the patch scaled by 1 + p (in [0, 1] units, torchvision's brightness)
    contrast    p: the patch's deviations from its own grey mean scaled by 1 + p (local contrast, in [0, 1] units;
                on the whole image it is torchvision's contrast)
    saturation  p: each pixel's deviation from its own grey value scaled by 1 + p (torchvision's saturation blend)
    warp        theta: a swirl, the patch's content rotated about its centre by theta * b(x, y) radians, b a
                cos^2 x cos^2 bump that is 1 at the centre and 0 on the patch's edge, so the warp stays inside the patch
                and joins the image continuously (bilinear resampling of the unwarped image)

Grey is the Rec. 601 luma. Every result is clipped to [-1, 1]. The strengths are one-sided (brighter, sharper, more
saturated, blurrier), the way the paper's rays point. A region that is the whole image makes an operator global.
"""

import math
from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms import functional as TF

from .object_patch import noise_direction

OPS = ("noise", "blur", "brightness", "contrast", "saturation", "warp")
LUMA = (0.299, 0.587, 0.114)


def box(region):
    """(r0, r1, c0, c1) of a rectangular region [H, W]."""
    rows, cols = np.nonzero(region)
    return int(rows.min()), int(rows.max()) + 1, int(cols.min()), int(cols.max()) + 1


def grey(x):
    """The luma of x [..., 3, H, W] in [0, 1] units, keeping the channel axis."""
    w = torch.tensor(LUMA, dtype=x.dtype, device=x.device).view(3, 1, 1)
    return (x * w).sum(-3, keepdim=True)


def swirl(img, r0, r1, c0, c1, theta):
    """img [1, 3, H, W] with the rectangle's content swirled by theta at its centre, bilinear."""
    _, _, h, w = img.shape
    ys, xs = torch.meshgrid(torch.arange(h, dtype=img.dtype, device=img.device),
                            torch.arange(w, dtype=img.dtype, device=img.device), indexing="ij")
    cy, cx = (r0 + r1 - 1) / 2, (c0 + c1 - 1) / 2
    hy, hx = (r1 - r0) / 2, (c1 - c0) / 2
    ty, tx = ((ys - cy) / hy).clamp(-1, 1), ((xs - cx) / hx).clamp(-1, 1)
    bump = torch.cos(math.pi / 2 * ty) ** 2 * torch.cos(math.pi / 2 * tx) ** 2
    a = theta * bump
    sy = cy + (ys - cy) * torch.cos(a) - (xs - cx) * torch.sin(a)       # where each output pixel samples from
    sx = cx + (ys - cy) * torch.sin(a) + (xs - cx) * torch.cos(a)
    grid = torch.stack([2 * sx / (w - 1) - 1, 2 * sy / (h - 1) - 1], -1)[None]
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=True)


def apply_patch_op(o, slot, region, op, strength, seed=0):
    """o' with operator `op` at `strength` on the patch `region` [H, W] of camera `slot` (see the module doc)."""
    if op == "noise":
        u = noise_direction(o, slot, region, seed)
        return replace(o, images=tuple((a + strength * d).clamp(-1, 1) for a, d in zip(o.images, u, strict=True)))
    img = o.images[slot]
    x = (img.double() + 1) / 2                                            # [0, 1]
    r0, r1, c0, c1 = box(region)
    if op == "blur":
        k = min(2 * math.ceil(3 * strength) + 1, 2 * (min(x.shape[-2:]) // 2) - 1)
        out = TF.gaussian_blur(x, [k, k], [float(strength)] * 2)
    elif op == "brightness":
        out = (1 + strength) * x
    elif op == "contrast":
        m = grey(x[..., r0:r1, c0:c1]).mean()
        out = m + (1 + strength) * (x - m)
    elif op == "saturation":
        g = grey(x)
        out = g + (1 + strength) * (x - g)
    elif op == "warp":
        out = swirl(x, r0, r1, c0, c1, float(strength))
    else:
        raise ValueError(f"unknown patch operator {op}")
    on = torch.as_tensor(region, device=img.device)
    patched = torch.where(on, (out.clamp(0, 1) * 2 - 1).to(img.dtype), img)
    images = list(o.images)
    images[slot] = patched
    return replace(o, images=tuple(images))
