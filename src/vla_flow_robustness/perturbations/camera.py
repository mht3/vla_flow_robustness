"""Physical camera rotation: the camera turned about its own axis in MuJoCo, and the scene re-rendered.

MuJoCo quaternions are (w, x, y, z). Camera-local axes: yaw about +Y (pan), pitch about +X (tilt), roll about +Z.
"""

import math
from contextlib import contextmanager

import numpy as np

CAMERA_NAMES = {"agentview": "agentview", "wrist": "robot0_eye_in_hand"}
LOCAL_AXES = {"pitch": 0, "yaw": 1, "roll": 2}


def normalise_quat(q):
    q = np.asarray(q, dtype=float)
    norm = float(np.linalg.norm(q))
    return q / norm if norm > 1e-9 else np.array([1.0, 0.0, 0.0, 0.0])


def quat_mul(a, b):
    w1, x1, y1, z1 = np.asarray(a, dtype=float)
    w2, x2, y2, z2 = np.asarray(b, dtype=float)
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_about_local_axis(base_quat, axis, degrees):
    """Rotate by `degrees` about the camera's own axis (right-multiplication makes the axis camera-local)."""
    theta = math.radians(float(degrees))
    local = np.zeros(3)
    local[LOCAL_AXES[axis]] = math.sin(theta / 2.0)
    return normalise_quat(quat_mul(base_quat, np.array([math.cos(theta / 2.0), *local])))


@contextmanager
def rotated_camera(model, camera, degrees, axis="yaw"):
    """Temporarily rotate one camera of a MuJoCo model; the original pose is restored on exit."""
    import mujoco

    i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, CAMERA_NAMES.get(camera, camera))
    base = model.cam_quat[i].copy()
    model.cam_quat[i] = [float(v) for v in quat_about_local_axis(base, axis, degrees)]
    try:
        yield
    finally:
        model.cam_quat[i] = base

