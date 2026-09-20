"""From lerobot's LiberoEnv down to raw MuJoCo, and what in the scene may be edited.

The wrapper chain on lerobot 0.6.1 / LIBERO / robosuite 1.4.0, built lazily by the first ``reset()``:

    LiberoEnv._env          LIBERO's OffScreenRenderEnv (proxies ``.sim``)
             ._env.env      the robosuite env (owns ``_get_observations``)
             .sim           robosuite's MjSim; ``.model._model`` / ``.data._data`` are mujoco.MjModel / MjData
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from typing import Any

import mujoco
import numpy as np

#: Bodies and geoms of the arm, which scene edits must not touch.
ROBOT_PREFIXES = ("robot", "gripper", "mount", "controller")


class EnvShapeChanged(RuntimeError):
    """The wrapper chain is not what we expect."""


@dataclass(frozen=True)
class Handles:
    model: mujoco.MjModel
    data: mujoco.MjData
    sim: Any
    robo_env: Any

    def forward(self) -> None:
        """Recompute derived quantities after a direct qpos/model edit."""
        mujoco.mj_forward(self.model, self.data)


def _walk(env) -> list:
    """Every wrapper from ``env`` inward, outermost first."""
    chain, node = [], env
    for _ in range(5):
        chain.append(node)
        for attr in ("_env", "env", "unwrapped"):
            child = getattr(node, attr, None)
            if child is not None and child is not node:
                node = child
                break
        else:
            break
    return chain


def find_sim(env):
    """``(sim, robosuite env)``: ``sim`` from the outermost node exposing one, the env from the deepest node that has
    ``_get_observations`` (LIBERO's wrapper proxies ``.sim`` but not the observations)."""
    chain = _walk(env)
    sim = next((n.sim for n in chain if getattr(n, "sim", None) is not None), None)
    if sim is None:
        raise EnvShapeChanged("no `.sim` found walking " + " -> ".join(type(n).__name__ for n in chain)
                              + ". LIBERO builds its scene lazily, so call env.reset() first.")
    robo = next((n for n in reversed(chain) if hasattr(n, "_get_observations")), chain[-1])
    return sim, robo


def raw_handles(env) -> Handles:
    sim, robo = find_sim(env)
    try:
        model, data = sim.model._model, sim.data._data
    except AttributeError as exc:
        raise EnvShapeChanged(f"{type(sim).__name__} does not expose `.model._model` / `.data._data`") from exc
    if not isinstance(model, mujoco.MjModel):
        raise EnvShapeChanged(f"expected mujoco.MjModel, got {type(model).__name__}")
    return Handles(model=model, data=data, sim=sim, robo_env=robo)


def _name(model, objtype, index) -> str:
    return mujoco.mj_id2name(model, objtype, index) or f"{objtype.name}{index}"


@dataclass(frozen=True)
class MovableObject:
    """A free-floating body."""

    name: str
    label: str
    body_id: int
    joint_id: int
    qpos_adr: int
    geom_ids: tuple[int, ...]

    def pose(self, data) -> np.ndarray:
        """[x, y, z, qw, qx, qy, qz] straight out of qpos."""
        return np.array(data.qpos[self.qpos_adr : self.qpos_adr + 7], dtype=float)

    def set_pose(self, data, pose) -> None:
        data.qpos[self.qpos_adr : self.qpos_adr + 7] = np.asarray(pose, dtype=float)


def _split(body_name: str) -> tuple[str, int | None]:
    """``butter_2_main`` -> ``("butter", 2)``: a readable label and the index LIBERO numbers duplicates with."""
    parts = body_name.removesuffix("_main").split("_")
    index = int(parts.pop()) if parts[-1].isdigit() else None
    return " ".join(parts) or body_name, index


def movable_objects(model) -> list[MovableObject]:
    """Free-joint bodies, robot excluded, in scene order, with unique labels.

    LIBERO scenes carry duplicates (``butter_1_main`` / ``butter_2_main``); a shared label would make one unreachable,
    and a viser dropdown with duplicate options unmounts the whole client.
    """
    out: list[MovableObject] = []
    for j in range(model.njnt):
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        body = int(model.jnt_bodyid[j])
        name = _name(model, mujoco.mjtObj.mjOBJ_BODY, body)
        if name.lower().startswith(ROBOT_PREFIXES):
            continue
        start = int(model.body_geomadr[body])
        out.append(MovableObject(name=name, label=_split(name)[0], body_id=body, joint_id=j,
                                 qpos_adr=int(model.jnt_qposadr[j]),
                                 geom_ids=tuple(range(start, start + int(model.body_geomnum[body])))))
    counts, seen = Counter(o.label for o in out), Counter()
    for i, obj in enumerate(out):
        if counts[obj.label] > 1:
            seen[obj.label] += 1
            out[i] = replace(obj, label=f"{obj.label} {_split(obj.name)[1] or seen[obj.label]}")
    return out


def camera_names(model) -> list[str]:
    return [_name(model, mujoco.mjtObj.mjOBJ_CAMERA, c) for c in range(model.ncam)]


def light_names(model) -> list[str]:
    return [_name(model, mujoco.mjtObj.mjOBJ_LIGHT, i) for i in range(model.nlight)]
