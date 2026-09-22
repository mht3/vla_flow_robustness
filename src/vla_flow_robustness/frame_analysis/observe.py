"""The observation o' a condition feeds the policy."""

from ..perturbations.image_direction import apply_image_direction, family_direction
from ..perturbations.patch_direction import apply_direction
from .conditions import RAY_REFERENCE


def frame_rays(policy, scene, clean):
    """Each family's direction at this frame: its normalised change at the reference level of RAY_REFERENCE."""
    o = policy.observe(scene.batch(clean))
    return {f: family_direction(o, policy.observe(scene.batch(scene.perturbed(clean, ref))))
            for f, ref in RAY_REFERENCE.items()}


def observe_condition(policy, scene, clean, cond, directions=None, rays=None):
    """Raw-image and camera conditions go through the simulator frame; patch directions and rays act on o itself."""
    if cond["op"] == "direction":
        return apply_direction(policy.observe(scene.batch(clean)), directions[cond["direction"]], cond["level"])
    if cond["op"] == "ray":
        return apply_image_direction(policy.observe(scene.batch(clean)), rays[cond["ray"]], cond["level"])
    return policy.observe(scene.batch(scene.perturbed(clean, cond)))
