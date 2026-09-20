"""Named, reversible edits to the MuJoCo scene: object poses, dropped textures, lights and the policy cameras.

Poses live in ``data``; textures, lights and cameras live in ``model``. The factory state is snapshotted and restored
before every re-apply, so repeated edits never compound.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import mujoco
import numpy as np

from .handles import Handles, MovableObject, camera_names, light_names, movable_objects

#: The model arrays the edits (and ``ScenePerturbation``'s background colour) write.
MODEL_FIELDS = ("geom_rgba", "geom_matid", "light_pos", "light_dir", "light_diffuse", "light_ambient",
                "light_castshadow", "cam_pos", "cam_quat", "cam_fovy")


@dataclass
class LightState:
    pos: list[float]
    dir: list[float]
    diffuse: list[float]
    ambient: list[float]
    castshadow: int


@dataclass
class CameraState:
    pos: list[float]
    quat: list[float]
    fovy: float


class SceneIntervention:
    """Requested edits, kept apart from the model so they can be replayed after a reset and saved to a file."""

    def __init__(self, handles: Handles) -> None:
        self.handles = handles
        self.objects: list[MovableObject] = movable_objects(handles.model)
        self._by_name = {o.name: o for o in self.objects}
        self._by_label = {o.label: o for o in self.objects}
        self.camera_names = camera_names(handles.model)
        self.light_names = light_names(handles.model)
        self._capture_baseline()
        self.poses: dict[str, list[float]] = {}
        self.textures_cleared: set[str] = set()
        self.lights: dict[str, LightState] = {}
        self.cameras: dict[str, CameraState] = {}

    def _capture_baseline(self) -> None:
        model = self.handles.model
        self._base = {name: getattr(model, name).copy() for name in MODEL_FIELDS}
        self._base_pose = {o.name: o.pose(self.handles.data) for o in self.objects}

    def rebind(self, handles: Handles) -> None:
        """Point at the sim ``env.reset()`` rebuilt (a new MjModel/MjData from the same XML) and replay every edit."""
        self.handles = handles
        self._capture_baseline()
        self._apply_model()
        self._apply_dynamic()
        handles.forward()

    def resolve(self, key: str) -> MovableObject | None:
        return self._by_name.get(key) or self._by_label.get(key)

    @property
    def object_labels(self) -> list[str]:
        return [o.label for o in self.objects]

    def baseline_pose(self, key: str) -> np.ndarray | None:
        obj = self.resolve(key)
        return None if obj is None else self._base_pose[obj.name].copy()

    def current_pose(self, key: str) -> np.ndarray | None:
        obj = self.resolve(key)
        return None if obj is None else obj.pose(self.handles.data)

    @property
    def active(self) -> bool:
        return bool(self.poses or self.textures_cleared or self.lights or self.cameras)

    def describe(self) -> str:
        def count(n: int, noun: str) -> str:
            return f"{n} {noun}{'s' if n > 1 else ''}"

        bits = []
        if self.poses:
            bits.append(f"{count(len(self.poses), 'object')} moved")
        if self.textures_cleared:
            bits.append(f"{len(self.textures_cleared)} untextured")
        if self.lights:
            bits.append(count(len(self.lights), "light"))
        if self.cameras:
            bits.append(f"camera {', '.join(self.cameras)}")
        return "; ".join(bits)

    # -- edits ------------------------------------------------------------- #

    def set_pose(self, key: str, pose) -> None:
        obj = self.resolve(key)
        if obj is None:
            raise KeyError(f"no movable object {key!r}; have {self.object_labels}")
        self.poses[obj.name] = [float(x) for x in np.asarray(pose, dtype=float)[:7]]

    def clear_pose(self, key: str) -> None:
        obj = self.resolve(key)
        if obj is not None:
            self.poses.pop(obj.name, None)

    def set_texture_cleared(self, key: str, cleared: bool) -> None:
        obj = self.resolve(key)
        if obj is None:
            return
        if cleared:
            self.textures_cleared.add(obj.name)
        else:
            self.textures_cleared.discard(obj.name)

    def set_light(self, name: str, **kw) -> None:
        state = self.light_state(name)
        for key, value in kw.items():
            if value is not None:
                setattr(state, key, int(value) if key == "castshadow" else [float(v) for v in value])
        self.lights[name] = state

    def light_state(self, name: str) -> LightState:
        return self.lights.get(name) or self._base_light_state(self._light_index(name))

    def set_camera(self, name: str, *, pos=None, quat=None, fovy=None) -> None:
        state = self.camera_state(name)
        if pos is not None:
            state.pos = [float(v) for v in pos]
        if quat is not None:
            state.quat = [float(v) for v in quat]
        if fovy is not None:
            state.fovy = float(fovy)
        self.cameras[name] = state

    def camera_state(self, name: str) -> CameraState:
        return self.cameras.get(name) or self._base_camera_state(self._camera_index(name))

    def base_camera_state(self, name: str) -> CameraState:
        """The camera as built, ignoring any edit: what relative camera controls anchor to."""
        return self._base_camera_state(self._camera_index(name))

    def reset_edits(self) -> None:
        self.poses.clear()
        self.textures_cleared.clear()
        self.lights.clear()
        self.cameras.clear()

    # -- realisation ------------------------------------------------------- #

    def restore(self) -> None:
        """Put the model and the objects back exactly as they were found."""
        self._write_model(self._base)
        for obj in self.objects:
            obj.set_pose(self.handles.data, self._base_pose[obj.name])
        self.handles.forward()

    def apply(self) -> None:
        """Restore, then realise every requested edit. Idempotent."""
        self.restore()
        self._apply_model()
        self._apply_dynamic()
        self.handles.forward()

    @contextlib.contextmanager
    def factory_model(self):
        """Factory cameras, lights, materials and colours for the block; object poses stay as they are."""
        model = self.handles.model
        edited = {name: getattr(model, name).copy() for name in MODEL_FIELDS}
        self._write_model(self._base)
        self.handles.forward()
        try:
            yield
        finally:
            self._write_model(edited)
            self.handles.forward()

    def _write_model(self, arrays: dict[str, np.ndarray]) -> None:
        for name, array in arrays.items():
            getattr(self.handles.model, name)[:] = array

    def _apply_model(self) -> None:
        model = self.handles.model
        for name in self.textures_cleared:
            model.geom_matid[list(self._by_name[name].geom_ids)] = -1
        for name, light in self.lights.items():
            i = self._light_index(name)
            model.light_pos[i], model.light_dir[i] = light.pos, light.dir
            model.light_diffuse[i], model.light_ambient[i] = light.diffuse, light.ambient
            model.light_castshadow[i] = light.castshadow
        for name, cam in self.cameras.items():
            i = self._camera_index(name)
            model.cam_pos[i], model.cam_quat[i], model.cam_fovy[i] = cam.pos, cam.quat, cam.fovy

    def _apply_dynamic(self) -> None:
        for name, pose in self.poses.items():
            self._by_name[name].set_pose(self.handles.data, pose)

    # -- lookup ------------------------------------------------------------ #

    def _base_light_state(self, i: int) -> LightState:
        b = self._base
        return LightState(pos=b["light_pos"][i].tolist(), dir=b["light_dir"][i].tolist(),
                          diffuse=b["light_diffuse"][i].tolist(), ambient=b["light_ambient"][i].tolist(),
                          castshadow=int(b["light_castshadow"][i]))

    def _base_camera_state(self, i: int) -> CameraState:
        b = self._base
        return CameraState(pos=b["cam_pos"][i].tolist(), quat=b["cam_quat"][i].tolist(), fovy=float(b["cam_fovy"][i]))

    def _light_index(self, name: str) -> int:
        i = mujoco.mj_name2id(self.handles.model, mujoco.mjtObj.mjOBJ_LIGHT, name)
        if i < 0:
            raise KeyError(f"no light {name!r}; have {self.light_names}")
        return i

    def _camera_index(self, name: str) -> int:
        i = mujoco.mj_name2id(self.handles.model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        if i < 0:
            raise KeyError(f"no camera {name!r}; have {self.camera_names}")
        return i
