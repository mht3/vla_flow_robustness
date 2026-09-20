"""The policy-camera sliders: offsets from a camera's factory pose, rotations about its own axes as in the paper."""

from __future__ import annotations

import numpy as np

from ...perturbations.camera import CAMERA_NAMES, normalise_quat, quat_about_local_axis, quat_mul

#: The only MuJoCo cameras rendered into LIBERO's policy batch.
POLICY_CAMERAS = tuple(CAMERA_NAMES.values())
ANGLES = ("yaw", "pitch", "roll")


def policy_camera_options(camera_names) -> list[str]:
    options = [name for name in POLICY_CAMERAS if name in camera_names]
    if not options:
        raise RuntimeError("LIBERO policy cameras are unavailable in this scene")
    return options


def camera_quat(base_quat, yaw: float, pitch: float, roll: float) -> np.ndarray:
    """base * R_yaw * R_pitch * R_roll about the camera's own axes.

    Zero-angle factors are skipped, so a single-axis edit is exactly the paper's ``quat_about_local_axis``.
    """
    quat = np.asarray(base_quat, dtype=float)
    for axis, degrees in zip(ANGLES, (yaw, pitch, roll), strict=True):
        if degrees:
            quat = quat_about_local_axis(quat, axis, degrees)
    return quat


def camera_angles(base_quat, quat) -> tuple[float, float, float]:
    """(yaw, pitch, roll) in degrees: the inverse of :func:`camera_quat`, so the sliders show the edit a camera
    carries instead of re-basing onto it."""
    b = np.asarray(base_quat, dtype=float)
    w, x, y, z = normalise_quat(quat_mul([b[0], -b[1], -b[2], -b[3]], quat))
    yaw = np.arctan2(2 * (x * z + w * y), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(-2 * (y * z - w * x), -1.0, 1.0))
    roll = np.arctan2(2 * (x * y + w * z), 1 - 2 * (x * x + z * z))
    return tuple(float(v) for v in np.degrees([yaw, pitch, roll]))
