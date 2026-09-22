"""Perturbations of the whole observation along one fixed direction, applied to the preprocessed images in [-1, 1].

The local analysis of the paper perturbs o along a direction and asks how far the actions move as the size of the
step grows. The 8-bit perturbations cannot do that below ||Delta o|| of a few units: a smaller brightness factor or
noise level does not shorten the step, it flips fewer rounding thresholds, and the pixel noise draws a new pattern at
every level. So each family gets one direction at the frame,

    u = (o_ref - o) / ||o_ref - o||,

the secant from o to the family at a reference level that clears the 8-bit quantisation, and o' = clip(o + s u)
reaches every size s in float space, as the patch directions of perturbations/patch_direction do. Every family is
then measured at the same sizes ||Delta o||, which mean something different physically for each but put their local
regimes, and where each ends, on one axis.

What the ray is differs by family (frame_analysis/conditions records the measurement): for brightness it is the
operator itself, which is linear up to its clip; for pixel noise it is one realisation of the pattern, where the
8-bit operator draws a new one at every level; for the wrist yaw it is a secant of the rotation, stable to a cosine
of about 0.9 under halving the angle, so beyond small sizes it is a blend toward the rotated image, not a rotation.
Runs record the achieved ||Delta o||, which the clip shortens at large sizes.
"""

from dataclasses import replace

import torch


def family_direction(o, o_ref):
    """u as one tensor per image slot of o (zeros where a slot does not change), of unit norm over all slots."""
    diff = [b.double() - a.double() for a, b in zip(o.images, o_ref.images, strict=True)]
    norm = torch.sqrt(sum((d**2).sum() for d in diff))
    if norm == 0:
        raise ValueError("the reference perturbation does not change the observation")
    return tuple((d / norm).to(a.dtype) for d, a in zip(diff, o.images, strict=True))


def apply_image_direction(o, u, norm):
    """o' = clip(o + norm * u) over every image slot."""
    return replace(o, images=tuple((a + norm * d).clamp(-1, 1) for a, d in zip(o.images, u, strict=True)))
