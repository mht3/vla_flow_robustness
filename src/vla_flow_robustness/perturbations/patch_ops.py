"""Image perturbations in model pixels [-1,1].

Brightness/contrast/saturation strength is an additive gain (0.1 = +10%);
noise is the pre-clipping L2 magnitude; blur is sigma in pixels; warp is radians.
Only the selected region changes. No simulator or object-segmentation code is needed.
"""

import math
from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms import functional as TF

OPS = ("noise", "blur", "brightness", "contrast", "saturation", "warp", "temperature", "gradient")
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
    if not np.isfinite(strength) or strength < 0:
        raise ValueError("strength must be finite and nonnegative")
    if slot not in o.cameras:
        raise ValueError("Selected slot is not a camera")
    region = np.asarray(region, dtype=bool)
    if region.shape != tuple(o.images[slot].shape[-2:]) or not region.any():
        raise ValueError("region must be a nonempty mask matching the image")
    if strength == 0:
        return o
    if op == "noise":
        g = np.random.default_rng(seed).standard_normal((3, *region.shape)) * region[None]
        g /= np.linalg.norm(g)
        u = [torch.zeros_like(img) for img in o.images]
        u[slot] = torch.as_tensor(g, device=u[slot].device, dtype=u[slot].dtype)[None]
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
    elif op == "temperature":
        gain = torch.tensor((1 + strength, 1.0, 1 - strength), dtype=x.dtype, device=x.device).view(3, 1, 1)
        out = x * gain / (1 + (LUMA[0] - LUMA[2]) * strength)
    elif op == "gradient":
        cols = torch.arange(x.shape[-1], dtype=x.dtype, device=x.device)
        ramp = ((cols - c0) / max(c1 - 1 - c0, 1)).clamp(0, 1)
        out = x * (1 - strength * ramp)
    else:
        raise ValueError(f"unknown patch operator {op}")
    on = torch.as_tensor(region, device=img.device)
    patched = torch.where(on, (out.clamp(0, 1) * 2 - 1).to(img.dtype), img)
    images = list(o.images)
    images[slot] = patched
    return replace(o, images=tuple(images))
