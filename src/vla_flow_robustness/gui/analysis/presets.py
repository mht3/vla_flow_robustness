"""Example perturbations in the viewer."""
IMAGE_TAGS = {(0,): "agentview", (1,): "wrist", (0, 1): "both"}


def image_condition(op, level, images=(0, 1)):
    return {"id": f"aug_{op}_{IMAGE_TAGS[tuple(images)]}_{level:+g}", "op": op, "level": float(level),
            "images": tuple(images)}


def camera_condition(camera, level):
    return {"id": f"cam_{camera}_yaw_{level:+g}", "op": "camera", "camera": camera, "level": float(level)}


FIELD_SHOWCASE = [image_condition("brightness", 1.2), image_condition("contrast", 0.8),
                  image_condition("hue", 0.05), image_condition("noise", 0.02), image_condition("noise", 0.2),
                  camera_condition("agentview", 5), camera_condition("wrist", 2), camera_condition("wrist", 10)]
