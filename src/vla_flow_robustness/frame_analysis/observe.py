"""The observation o' a condition feeds the policy."""

from ..perturbations.patch_direction import apply_direction


def observe_condition(policy, scene, clean, cond, directions=None):
    """Raw-image and camera conditions go through the simulator frame; patch directions act on o itself."""
    if cond["op"] == "direction":
        return apply_direction(policy.observe(scene.batch(clean)), directions[cond["direction"]], cond["level"])
    return policy.observe(scene.batch(scene.perturbed(clean, cond)))
