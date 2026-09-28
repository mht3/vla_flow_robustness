"""Gaussian pixel noise on a square patch of whole SigLIP tokens over a task object, in the policy's image space.

The patch is a side x side block of 14 x 14 tokens of one camera's policy image (224 x 224, mirrored left-right
against the upright render; 224 = 16 x 14, so the token grid mirrors onto itself), the block holding the most pixels
of one object. The object's pixels are found by recolouring every geom under its body in the simulator and diffing
the policy input. The direction is one fixed realisation of i.i.d. N(0, 1) noise on every pixel and channel of the
patch, u = g / ||g||, and o' = clip(o + s u) -- like the paper's pixel-noise ray, but float noise on one patch of one
camera instead of an 8-bit secant of both. Past the clip the achieved ||Delta o|| falls short of s and the noise
saturates toward +-1 per channel (clipped_share).
"""

import mujoco
import numpy as np
import torch

from .patch_direction import PATCH


def object_mask(policy, scene, o, body):
    """{camera slot: [H, W] bool}, the pixels of `body` (and every body under it) in each policy image of o.

    `scene` is the FrameScene o was rendered from. The recolouring is undone before returning."""
    model = scene.session.handles.model
    root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{body}_main")
    if root < 0:
        raise ValueError(f"no body {body}_main in the scene")
    under = {root}
    for b in range(model.nbody):
        chain = [b]
        while chain[-1] > 0 and chain[-1] not in under:
            chain.append(int(model.body_parentid[chain[-1]]))
        if chain[-1] in under:
            under.update(chain)
    geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] in under]
    rgba, matid = model.geom_rgba.copy(), model.geom_matid.copy()
    model.geom_matid[geoms] = -1
    model.geom_rgba[geoms] = (0.0, 1.0, 0.0, 1.0)
    try:
        marked = policy.observe(scene.batch(scene.render()))
    finally:
        model.geom_rgba[:], model.geom_matid[:] = rgba, matid
    mask = {s: ((marked.images[s][0] - o.images[s][0]).abs().amax(0) > 0.05).cpu().numpy() for s in o.cameras}
    if not any(m.any() for m in mask.values()):
        raise ValueError(f"{body} is not visible in any camera")
    return mask


def square_block(mask, side):
    """The side x side block of whole tokens holding the most of `mask` [H, W]: its pixel mask and top-left token."""
    grid = mask.shape[0] // PATCH
    cover = mask.reshape(grid, PATCH, grid, PATCH).sum((1, 3))
    best = max(((r, c) for r in range(grid - side + 1) for c in range(grid - side + 1)),
               key=lambda rc: cover[rc[0]:rc[0] + side, rc[1]:rc[1] + side].sum())
    tokens = np.zeros((grid, grid), dtype=bool)
    tokens[best[0]:best[0] + side, best[1]:best[1] + side] = True
    return np.kron(tokens, np.ones((PATCH, PATCH), dtype=bool)), best


def noise_direction(o, slot, region, seed=0):
    """u, one tensor per image slot of o: i.i.d. N(0, 1) on every pixel and channel of `region` in camera `slot`,
    zero elsewhere, of unit norm over all slots (apply with image_direction.apply_image_direction)."""
    g = np.random.default_rng(seed).standard_normal((3, *region.shape)) * region[None]
    g /= np.linalg.norm(g)
    u = [torch.zeros_like(img) for img in o.images]
    u[slot] = torch.as_tensor(g, dtype=u[slot].dtype, device=u[slot].device)[None]
    return tuple(u)


def clipped_share(o_prime, slot, region):
    """The share of the patch's values (pixels x channels) the clip holds at -1 or 1."""
    return float((o_prime.images[slot][0][:, torch.as_tensor(region)].abs() == 1).double().mean())


def edge_block(mask, side, share=0.5, direction="right"):
    """A side x side pixel square straddling the object's edge: square_block's (whole tokens, the most object) slid
    one pixel at a time to the `direction` ("right" or "left") of the displayed image (the policy image is mirrored:
    right is toward smaller columns) until its object share first falls to `share`, the nearer of the two squares
    around that crossing. Returns its pixel mask, top-left pixel and object share."""
    _, (tr, tc) = square_block(mask, side // PATCH)
    r0, c0 = tr * PATCH, tc * PATCH
    step = -1 if direction == "right" else 1
    last = mask.shape[1] - side

    def share_at(c):
        return float(mask[r0:r0 + side, c:c + side].mean())

    c = c0
    while 0 < c < last and share_at(c) > share:
        c += step
    if c != c0 and abs(share_at(c - step) - share) < abs(share_at(c) - share):
        c -= step
    region = np.zeros_like(mask, dtype=bool)
    region[r0:r0 + side, c:c + side] = True
    return region, (r0, c), share_at(c)


def centred_block(mask, side):
    """The side x side pixel square centred on the centroid of the object's pixels (clipped to the image; not on the
    token grid). Returns its pixel mask, top-left pixel and object share."""
    r0, c0 = (int(np.clip(round(v - side / 2), 0, n - side)) for v, n in zip(np.argwhere(mask).mean(0), mask.shape,
                                                                             strict=True))
    region = np.zeros_like(mask, dtype=bool)
    region[r0:r0 + side, c0:c0 + side] = True
    return region, (r0, c0), float(mask[region].mean())
