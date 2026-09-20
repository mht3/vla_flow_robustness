"""J^o = d(Pi z_N)/do, the executed chunk's first-order sensitivity to the camera inputs, and each patch's worst
direction.

Along the clean trajectory of one shared noise z_0, J^o = Pi sum_l T_{N,l+1} J^c_l dc/do, where o is the
preprocessed camera images in [-1, 1]. Reverse mode gives one row of J^o (one executed coordinate) over every pixel of
both cameras at once, and the backward pass is vmapped over a block of rows, so the pipeline runs forward once per draw.

A patch R is one SigLIP token: 14 x 14 pixels of one camera. Among unit perturbations confined to R, the top
right-singular vector v1(R) of J^o_R stacked over m draws maximizes the first-order paired mean-square response
E ||J^o Delta o||^2, and s(R) = sigma_max / sqrt(m) is the root of that maximum.
"""

import math
from dataclasses import replace

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..perturbations.patch_direction import PATCH
from ..robustness_bound.transport import ACTION_DIM, N_EXEC

N_OUT = N_EXEC * ACTION_DIM


def executed_map(policy, o, z0):
    """The map (camera images [1, 3, 224, 224] in slot order) -> Pi z_N [70], for one draw z0 [1, chunk, 32]."""

    def f(*cams):
        images = list(o.images)
        for slot, x in zip(o.cameras, cams, strict=True):
            images[slot] = x
        c = policy.context(replace(o, images=tuple(images)))
        z = z0
        for k in range(policy.N):
            z = policy.step(c, z, k)
        return z[0, :N_EXEC, :ACTION_DIM].flatten()

    return f


def camera_images(o):
    return tuple(o.images[slot][:1] for slot in o.cameras)


def draw_jacobian(policy, o, z0, rows):
    """J^o [70, cameras, 3, 224, 224] for one draw z0 [1, chunk, 32]; `rows` cotangents share one backward pass."""
    with sdpa_kernel(SDPBackend.MATH):
        _, vjp = torch.func.vjp(executed_map(policy, o, z0), *camera_images(o))
        eye = torch.eye(N_OUT, device=z0.device)
        return torch.cat([torch.cat(torch.func.vmap(vjp)(e), 1) for e in eye.split(rows)])


def image_jacobian(policy, o, z0, rows=5):
    """J^o [m, 70, cameras, 3, 224, 224] for draws z0 [m, chunk, 32], float32 on the CPU.

    One draw's forward graph (~7 GB) is alive at a time; each row of a backward pass adds ~0.2 GB.
    """
    return torch.stack([draw_jacobian(policy, o, z[None], rows).cpu() for z in z0])


def jacobian_vector_product(policy, o, z0, tangent):
    """J^o tangent [70] for one draw z0 [1, chunk, 32] by forward mode; tangent [cameras, 3, 224, 224]."""
    with sdpa_kernel(SDPBackend.MATH):
        return torch.func.jvp(executed_map(policy, o, z0), camera_images(o), tuple(dx[None] for dx in tangent))[1]


@torch.no_grad()
def central_difference(policy, o, z0, tangent, eps):
    """(Pi z_N(o + eps t) - Pi z_N(o - eps t)) / (2 eps) [70], unclipped, for one draw z0 [1, chunk, 32]."""
    f, cams = executed_map(policy, o, z0), camera_images(o)
    with sdpa_kernel(SDPBackend.MATH):
        plus, minus = (f(*(x + s * dx[None] for x, dx in zip(cams, tangent, strict=True))) for s in (eps, -eps))
    return (plus - minus) / (2 * eps)


def patch_blocks(jac):
    """J^o [m, 70, cameras, 3, H, W] -> per-patch blocks [cameras, H/P, W/P, m*70, 3*P*P]."""
    m, n, cams, ch, h, w = jac.shape
    b = jac.reshape(m * n, cams, ch, h // PATCH, PATCH, w // PATCH, PATCH).permute(1, 3, 5, 0, 2, 4, 6)
    return b.reshape(cams, h // PATCH, w // PATCH, m * n, ch * PATCH * PATCH)


def patch_directions(jac, top=4):
    """Per patch, from J^o stacked over its m draws (float64 eigendecomposition of the 588 x 588 Gram matrix):

    score  s(R) = sigma_max / sqrt(m) [cameras, 16, 16]
    sigma  the `top` largest singular values / sqrt(m) [cameras, 16, 16, top]
    iso    ||J^o_R||_F / sqrt(588 m): the rms response to a uniformly random unit direction on R
    v      v1(R) [cameras, 16, 16, 3, P, P], signed so that its largest-magnitude entry is positive
    """
    m, ch = jac.shape[0], jac.shape[3]
    grams = []
    for blocks in patch_blocks(jac):
        a = blocks.double()
        grams.append(a.transpose(-1, -2) @ a)
    gram = torch.stack(grams)
    evals, evecs = torch.linalg.eigh(gram)
    sigma = evals.flip(-1)[..., :top].clamp_min(0).sqrt() / math.sqrt(m)
    v = evecs[..., -1]
    v = v * torch.gather(v, -1, v.abs().argmax(-1, keepdim=True)).sign()
    iso = (gram.diagonal(dim1=-2, dim2=-1).sum(-1) / (m * v.shape[-1])).sqrt()
    return {"score": sigma[..., 0], "sigma": sigma, "iso": iso, "v": v.reshape(*v.shape[:-1], ch, PATCH, PATCH)}


def pixel_sensitivity(jac):
    """Per pixel, (E ||J^o_pixel||_F^2)^(1/2) over its 70 x 3 block (outputs x channels): [cameras, H, W]."""
    return jac.pow(2).sum((1, 3)).mean(0).sqrt()
