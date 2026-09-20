"""Named perturbations of one frame. Ids follow the stored runs: aug_<op>_<images>_<level>, cam_<camera>_yaw_<level>."""

IMAGE_TAGS = {(0,): "agentview", (1,): "wrist", (0, 1): "both"}


def image_condition(op, level, images=(0, 1)):
    return {"id": f"aug_{op}_{IMAGE_TAGS[tuple(images)]}_{level:+g}", "op": op, "level": float(level),
            "images": tuple(images)}


def camera_condition(camera, level):
    return {"id": f"cam_{camera}_yaw_{level:+g}", "op": "camera", "camera": camera, "level": float(level)}


def direction_condition(which, norm):
    """A patch's worst Jacobian direction (which: "worst" patch or a "random" patch) scaled to ||Delta o|| = norm
    before the clip to [-1, 1]; runs record the achieved ||Delta o||."""
    return {"id": f"patch_{which}_{norm:g}", "op": "direction", "direction": which, "level": float(norm),
            "family": f"patch_{which}"}


DOSE_LEVELS = {
    "brightness": [1.05, 1.1, 1.15, 1.2, 1.4, 1.8, 2.2, 2.5],
    "noise": [0.005, 0.01, 0.05, 0.075, 0.1, 0.15, 0.2, 0.4, 0.6],
    "wrist_yaw": [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0, 1.5, 2.0, 5.0, 10.0, 20.0],
}

# From the linear range of the worst direction (~0.03) to past the clip onset (3.8 random, 5.9 worst; 20 achieves ~15).
PATCH_NORMS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]

DOSE = ([image_condition("brightness", v) for v in DOSE_LEVELS["brightness"]]
        + [image_condition("noise", v) for v in DOSE_LEVELS["noise"]]
        + [camera_condition("wrist", v) for v in DOSE_LEVELS["wrist_yaw"]]
        + [direction_condition(w, v) for w in ("worst", "random") for v in PATCH_NORMS])

# The velocity-field plane is fitted to cover these clouds, so the flow_fields figure keeps its extent.
FIELD_SHOWCASE = [image_condition("brightness", 1.2), image_condition("contrast", 0.8),
                  image_condition("hue", 0.05), image_condition("noise", 0.02), image_condition("noise", 0.2),
                  camera_condition("agentview", 5), camera_condition("wrist", 2), camera_condition("wrist", 10)]

# Per-step runs of the bound (flow_steps figure): brightness as 1 + theta, noise std theta, wrist yaw in degrees,
# patch directions at ||Delta o|| = theta. These three families act on uint8 pixels, so below theta ~ 0.01 a smaller
# level does not shrink Delta o along a fixed direction: it turns the direction as the rounding threshold sweeps the
# histogram, and at brightness theta = 0.002 it leaves the image bitwise unchanged. The patch directions perturb in
# the float domain and reach ||Delta o|| / ||o|| ~ 5e-5, so they, not these, are the sweep that probes the linear
# regime of the bound.
FLOW_STEP_LEVELS = {
    "brightness": [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.4, 0.8, 1.2, 1.5],
    "noise": [0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.15, 0.2, 0.4, 0.6],
    "wrist_yaw": [0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 1.0, 1.5, 2.0, 5.0, 10.0, 20.0],
}


def flow_step_condition(family, theta):
    if family == "brightness":
        c = image_condition("brightness", 1 + theta)
    elif family == "noise":
        c = image_condition("noise", theta)
    elif family == "wrist_yaw":
        c = camera_condition("wrist", theta)
    else:
        raise ValueError(f"unknown flow-step family {family!r}")
    return {**c, "id": f"{family}_{theta:g}", "family": family, "theta": float(theta)}


FLOW_STEPS = ([flow_step_condition(f, t) for f, levels in FLOW_STEP_LEVELS.items() for t in levels]
              + [{**direction_condition(w, v), "theta": float(v)} for w in ("worst", "random") for v in PATCH_NORMS])

# What each figure shows.
CAMERA_INPUTS = {"brightness": [image_condition("brightness", v) for v in (1.2, 1.8, 2.2, 2.5)],
                 "noise": [image_condition("noise", v) for v in (0.05, 0.1, 0.2, 0.6)],
                 **{f"patch_{w}": [direction_condition(w, v) for v in (0.5, 2, 5, 20)] for w in ("worst", "random")}}
CAMERA_INPUT_IDS = [c["id"] for conds in CAMERA_INPUTS.values() for c in conds]
FIELD_ROWS = [image_condition("brightness", 1.2)["id"], image_condition("noise", 0.02)["id"],
              camera_condition("wrist", 2)["id"]]
FLOW_STEP_PICKS = {"brightness": ["brightness_0.4", "brightness_1.5"], "noise": ["noise_0.05", "noise_0.4"],
                   "wrist_yaw": ["wrist_yaw_0.2", "wrist_yaw_2"]}
