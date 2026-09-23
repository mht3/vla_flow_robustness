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


SCALE_LEVELS = {
    "brightness": [1.05, 1.1, 1.15, 1.2, 1.4, 1.8, 2.2, 2.5],
    "noise": [0.005, 0.01, 0.05, 0.075, 0.1, 0.15, 0.2, 0.4, 0.6],
    "wrist_yaw": [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0, 1.5, 2.0, 5.0, 10.0, 20.0],
}

# From the linear range of the worst direction (~0.03) to past the clip onset (3.8 random, 5.9 worst; 20 achieves ~15).
SIZES = [round(m * 10.0**e, 6) for e in (-2, -1, 0, 1) for m in (1, 1.4, 2, 3, 4, 5, 7)] + [100.0]   # 29 per class
PATCH_NORMS = [s for s in SIZES if s <= 20.0]          # the clip shortens a patch direction beyond ~5
# The patch directions are the families whose backbone curvature M_VLM is largest (~4e3 worst, ~1e3 random), so the
# W2 bound's (M_VLM / 2) ||Delta o||^2 term only falls under the shift itself below ||Delta o|| ~ 0.01; these sizes
# carry the per-step runs down there, still ten float32 floors above the 1e-4 controls.
SMALL_PATCH_NORMS = [0.0002, 0.0005, 0.001, 0.002, 0.005]
# Every family is measured from ||Delta o|| = 1e-4 (its control, below) up: TINY_NORMS carry the rays under the common
# grid. In float32 the measured shift has a floor of ~2-8e-6 action units, so a ray's points under ~1e-3 (brightness:
# ~3e-2) are recorded but drawn hollow: within ten floors, not resolved.
TINY_NORMS = [0.0002, 0.0005, 0.001, 0.002, 0.005]

# One direction per family at the clean frame (perturbations/image_direction), every family at the same sizes
# ||Delta o||: the 1-2-5 grid of the patch directions, carried up to the sizes whole-image changes reach. The reference
# level fixes the direction as the secant from o to the family at that level. Measured over three frames, the cosine
# between the secant at a level and at half of it is 0.998-0.999 for brightness x1.1, so that ray is the operator
# itself; 0.87-0.92 for a 0.2 degree wrist yaw, the most stable of 0.1-2 degrees (0.54-0.77 at 1-2 degrees), so that
# ray is a secant of the rotation, not its tangent; and 0.00 for pixel noise, whose operator draws a new pattern at
# every level, so that ray is one realisation of it.
RAY_REFERENCE = {"brightness": image_condition("brightness", 1.1), "noise": image_condition("noise", 0.05),
                 "wrist_yaw": camera_condition("wrist", 0.2)}
# Five more directions, run overnight on request, all image operators: contrast, colour (hue, saturation), a digital
# zoom and a Gaussian blur (sigma 1 pixel). Each ray is the secant from o to the operator at its reference level, as
# above.
EXTRA_RAY_REFERENCE = {"contrast": image_condition("contrast", 1.1), "hue": image_condition("hue", 0.05),
                       "saturation": image_condition("saturation", 1.2), "zoom": image_condition("zoom", 1.05),
                       "gaussian_blur": image_condition("gaussian_blur", 1.0)}
RAY_REFERENCE = {**RAY_REFERENCE, **EXTRA_RAY_REFERENCE}
MAIN_RAYS = ("brightness", "noise", "wrist_yaw")     # the rays of the paper's five families
RAY_NORMS = TINY_NORMS + SIZES + [200.0, 500.0]   # 2e-4 ... 100 on the common grid, and two sizes deep in the clip
CONTROL_NORM = 1e-4       # a step too small to move the actions: what it measures is the float32 floor of the run


def ray_condition(family, norm):
    """The family's direction at the frame scaled to ||Delta o|| = norm before the clip to [-1, 1]; runs record the
    achieved ||Delta o||."""
    return {"id": f"ray_{family}_{norm:g}", "op": "ray", "ray": family, "level": float(norm),
            "reference": RAY_REFERENCE[family]["level"], "family": f"ray_{family}", "theta": float(norm)}


RAYS = [ray_condition(f, v) for f in MAIN_RAYS for v in RAY_NORMS]
# One control per common-scale family. At ||Delta o|| = 1e-4 the true shift is below the float32 resolution of
# VLM(o') and of z' - z, so rms(S(delta - delta_hat)) there is the floor of the measurement along that direction;
# figures draw a point hollow when its measured shift is within ten floors. Controls are never drawn themselves.
CONTROLS = ([{**ray_condition(f, CONTROL_NORM), "control": True} for f in RAY_REFERENCE]
            + [{**direction_condition(w, CONTROL_NORM), "theta": CONTROL_NORM, "control": True}
               for w in ("worst", "random")])

PERTURBATION_SCALE = ([image_condition("brightness", v) for v in SCALE_LEVELS["brightness"]]
        + [image_condition("noise", v) for v in SCALE_LEVELS["noise"]]
        + [camera_condition("wrist", v) for v in SCALE_LEVELS["wrist_yaw"]]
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
    "brightness": [0.02, 0.05, 0.1, 0.15, 0.2, 0.4, 0.8, 1.2, 1.5],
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
              + [{**direction_condition(w, v), "theta": float(v)} for w in ("worst", "random")
                 for v in SMALL_PATCH_NORMS + PATCH_NORMS])
FLOW_STEPS += RAYS + CONTROLS
# The local three-way residual split is measured on the 8-bit operators and the patch directions at their 1-2-5
# sizes; the rays are left out of it (their accumulated channels come from the row differences for free).
RESIDUAL_CONDITIONS = [c for c in FLOW_STEPS if c["op"] != "ray" and not c.get("control")
                       and (c["op"] != "direction" or c["level"] in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0,
                                                                     10.0, 20.0))]

# What each figure shows.
CAMERA_INPUTS = {"brightness": [image_condition("brightness", v) for v in (1.2, 1.8, 2.2, 2.5)],
                 "noise": [image_condition("noise", v) for v in (0.05, 0.1, 0.2, 0.6)],
                 **{f"patch_{w}": [direction_condition(w, v) for v in (0.5, 2, 5, 20)] for w in ("worst", "random")}}
CAMERA_INPUT_IDS = [c["id"] for conds in CAMERA_INPUTS.values() for c in conds]
FIELD_ROWS = [image_condition("brightness", 1.2)["id"], image_condition("noise", 0.02)["id"],
              camera_condition("wrist", 2)["id"]]
FLOW_STEP_PICKS = {"brightness": ["brightness_0.4", "brightness_1.5"], "noise": ["noise_0.05", "noise_0.4"],
                   "wrist_yaw": ["wrist_yaw_0.2", "wrist_yaw_2"]}


# A wider set of a frame's conditions, for a run on another scene of the task (select_frames --init-state): each
# family at a few sizes from small to moderate.
SCENE_SET = ([flow_step_condition("brightness", t) for t in (0.02, 0.1)]
             + [flow_step_condition("noise", t) for t in (0.01, 0.05)]
             + [flow_step_condition("wrist_yaw", t) for t in (0.1, 0.5)]
             + [ray_condition(f, v) for f in RAY_REFERENCE for v in (0.01, 0.1, 1.0, 5.0, 20.0)]
             + [{**direction_condition(w, v), "theta": float(v)} for w in ("worst", "random") for v in (0.001, 0.01, 0.1)]
             + CONTROLS)
COARSE_SIZES = (0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0)
# The extra rays at the 1-2-5 sizes with their controls: the "extra" set of the runners (run overnight, apart from the
# five families of the paper's figures, which FLOW_STEPS holds).
EXTRA_SET = ([ray_condition(f, v) for f in EXTRA_RAY_REFERENCE for v in RAY_NORMS if v in COARSE_SIZES]
             + [c for c in CONTROLS if c.get("ray") in EXTRA_RAY_REFERENCE])
# The six families of style.MAIN_SCALE on a 1-2-5 size grid: the set the directional-vs-ball curvature comparison
# runs on (paper draft 15, eq. 38 against the joint worst-case ball). Every one is a ray, so the direction is fixed
# and every size shares it.
MAIN_SCALE_FAMILIES = ("brightness", "noise", "contrast", "zoom", "gaussian_blur", "saturation")
GAP_SIZES = (0.01, 0.05, 0.2, 1.0, 5.0, 20.0, 100.0)
MAIN6_SET = [ray_condition(f, v) for f in MAIN_SCALE_FAMILIES for v in GAP_SIZES]

SETS = {"scene": SCENE_SET, "extra": EXTRA_SET, "main6": MAIN6_SET}


def coarse(conditions):
    """The same conditions with the rays and patch directions thinned to the 1-2-5 sizes: half the GPU time of the
    full common grid, for frames that only need the shape of the curves."""
    return [c for c in conditions if c["op"] not in ("ray", "direction") or c.get("control")
            or c["level"] in COARSE_SIZES]
