"""The experiment file: a scene, an instruction and the image effects, enough to rebuild one condition exactly."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from ...sim.scene import SceneIntervention
from .tasks import list_tasks, task_id_of

VERSION = 2


def _take(cls, data: dict[str, Any] | None):
    """Build a dataclass from a dict, ignoring keys it does not declare (older or newer files still open)."""
    if not data:
        return cls()
    known = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class SceneConfig:
    """Everything that changes the simulator rather than the sensor. Defaults are the paper's object frame."""

    suite: str = "libero_object"
    task_id: int = 5
    seed: int = 1000
    #: LIBERO's initial layout (0-49); a reset otherwise advances to the next one.
    init_state: int = 0
    placement_jitter: float = 0.0
    #: body name -> [x, y, z, qw, qx, qy, qz]
    object_poses: dict[str, list[float]] = field(default_factory=dict)
    background_color: str = "none"
    #: light name -> {"pos", "dir", "diffuse", "ambient", "castshadow"}
    lights: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: camera name -> {"pos", "quat", "fovy"}
    cameras: dict[str, dict[str, Any]] = field(default_factory=dict)
    textures_cleared: list[str] = field(default_factory=list)


@dataclass
class LanguageConfig:
    """What the policy is conditioned on; the simulator still scores the task."""

    instruction: str = ""


@dataclass
class ObservationConfig:
    """Image effects, in the units of ``vla_flow_robustness.perturbations`` (noise std is a fraction of 255).

    Version 1 files stored noise in 0-255 and hue in OpenCV degrees under other keys; those keys are ignored.
    """

    brightness: float = 1.0
    noise: float = 0.0
    contrast: float = 1.0
    saturation: float = 1.0
    hue: float = 0.0
    sharpness: float = 1.0
    zoom: float = 1.0
    gaussian_blur: float = 0.0
    blur: int = 0
    grayscale: bool = False
    cameras: str = "both"
    preset: str = "clean"


@dataclass
class ExperimentConfig:
    version: int = VERSION
    checkpoint: str = ""
    note: str = ""
    scene: SceneConfig = field(default_factory=SceneConfig)
    language: LanguageConfig = field(default_factory=LanguageConfig)
    observation: ObservationConfig = field(default_factory=ObservationConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperimentConfig:
        version = int(data.get("version", VERSION))
        if version > VERSION:
            raise ValueError(f"experiment file is version {version}; this build understands {VERSION}")
        return cls(checkpoint=data.get("checkpoint", ""), note=data.get("note", ""),
                   scene=_take(SceneConfig, data.get("scene")),
                   language=_take(LanguageConfig, data.get("language")),
                   observation=_take(ObservationConfig, data.get("observation")))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Atomic: a half-written config that still parses is worse than none.
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2) + "\n")
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> ExperimentConfig:
        return cls.from_dict(json.loads(Path(path).read_text()))


def write_scene(edits: SceneIntervention, scene: SceneConfig) -> None:
    scene.object_poses = {k: list(v) for k, v in edits.poses.items()}
    scene.textures_cleared = sorted(edits.textures_cleared)
    scene.lights = {k: asdict(v) for k, v in edits.lights.items()}
    scene.cameras = {k: asdict(v) for k, v in edits.cameras.items()}


def read_scene(edits: SceneIntervention, scene: SceneConfig) -> list[str]:
    """Replace the edits with the config's. Returns the names this scene does not have."""
    edits.reset_edits()
    missing: list[str] = []
    for name, pose in scene.object_poses.items():
        if edits.resolve(name) is None:
            missing.append(name)
        else:
            edits.set_pose(name, pose)
    for name in scene.textures_cleared:
        edits.set_texture_cleared(name, True)
    for name, light in scene.lights.items():
        if name in edits.light_names:
            edits.set_light(name, **light)
        else:
            missing.append(name)
    for name, cam in scene.cameras.items():
        if name in edits.camera_names:
            edits.set_camera(name, **cam)
        else:
            missing.append(name)
    return missing


def config_from_controls(app) -> ExperimentConfig:
    """The experiment the viewer's controls describe now."""
    cfg = app.config
    cfg.checkpoint = app.options.checkpoint
    scene = cfg.scene
    scene.suite, scene.task_id = app.suite.value, task_id_of(app.task.value)
    scene.seed, scene.init_state = int(app.seed.value), int(app.init_state.value)
    scene.placement_jitter, scene.background_color = float(app.jitter.value), app.background_color.value
    write_scene(app.session.scene, scene)
    cfg.language.instruction = app.instruction.value
    defaults = ObservationConfig()
    for key, handle in app.effects.items():
        setattr(cfg.observation, key, type(getattr(defaults, key))(handle.value))
    cfg.observation.cameras = app.effect_cameras.value
    cfg.observation.preset = app.obs_preset.value
    return cfg


def config_to_controls(app, cfg: ExperimentConfig) -> None:
    """Mirror a loaded config into every widget, so no control shows a value the policy is not fed."""
    app.suite.value = cfg.scene.suite
    app.task.options = list_tasks(cfg.scene.suite)
    app.task.value = app.task.options[cfg.scene.task_id]
    app.seed.value = cfg.scene.seed
    app.init_state.value = cfg.scene.init_state
    app.jitter.value = cfg.scene.placement_jitter
    app.background_color.value = cfg.scene.background_color
    app.instruction.value = cfg.language.instruction or app.session.task_description
    for key, handle in app.effects.items():
        handle.value = getattr(cfg.observation, key)
    app.effect_cameras.value = cfg.observation.cameras
    app.obs_preset.value = cfg.observation.preset
