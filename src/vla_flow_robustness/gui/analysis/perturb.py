"""The viewer's image effects and scene sweeps.

Image effects go through the paper's operators (``vla_flow_robustness.perturbations``), so a condition set in the GUI
feeds the policy byte-for-byte the images the paper's sweeps did: one active operator on the listed cameras equals
``perturbations.apply``. Box blur and grayscale are GUI-only extras. Effects are applied to the raw camera images, before
lerobot's preprocessing, and to the displayed frame, so what is shown is what the policy is fed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ...frame_analysis.conditions import FIELD_SHOWCASE
from ...perturbations import IDENTITY, IMAGE_KEYS, perturb_image
from ...sim.handles import ROBOT_PREFIXES, find_sim

# Order of application when several effects are on; noise last, so it is the paper's noise image on top.
PAPER_ORDER = ("zoom", "hue", "saturation", "contrast", "brightness", "sharpness", "gaussian_blur")

CAMERA_CHOICES = {"both": (0, 1), "agentview": (0,), "wrist": (1,)}

OBS_PRESETS = {
    "clean": {},
    "sensor noise": {"noise": 0.1},
    "heavy noise": {"noise": 0.25},
    "dim": {"brightness": 0.45},
    "bright / washed out": {"brightness": 1.6, "contrast": 0.6},
    "blurred": {"blur": 7},
    "grayscale": {"grayscale": True},
    "hue shifted": {"hue": 0.33},
    # The paper's velocity-field showcase conditions, by their result ids.
    **{c["id"]: {c["op"]: c["level"]} for c in FIELD_SHOWCASE if c["op"] != "camera"},
}

BACKGROUND_COLORS: dict[str, tuple[float, float, float] | None] = {
    "none": None,
    "red": (0.85, 0.15, 0.15),
    "green": (0.15, 0.70, 0.25),
    "blue": (0.15, 0.30, 0.85),
    "yellow": (0.95, 0.85, 0.15),
    "magenta": (0.85, 0.15, 0.75),
    "white": (0.95, 0.95, 0.95),
    "black": (0.05, 0.05, 0.05),
}


@dataclass(frozen=True)
class ImageEffects:
    """Effects on the raw HWC uint8 camera images, in the paper's units (noise std is a fraction of 255).

    ``regions`` (camera key -> raw-image rectangles ``(y0, y1, x0, x1)``) confines every effect to the selected
    patches; a camera with no entry is then passed through untouched.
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
    images: tuple[int, ...] = (0, 1)
    regions: dict[str, tuple[tuple[int, int, int, int], ...]] = field(default_factory=dict)

    @property
    def paper_ops(self) -> list[tuple[str, float]]:
        return [(op, getattr(self, op)) for op in (*PAPER_ORDER, "noise") if getattr(self, op) != IDENTITY[op]]

    @property
    def active(self) -> bool:
        return bool(self.paper_ops) or self.blur > 1 or self.grayscale

    def describe(self) -> str:
        if not self.active:
            return "clean"
        bits = [f"{op}={value:g}" for op, value in self.paper_ops]
        if self.blur > 1:
            bits.append(f"blur={self.blur}")
        if self.grayscale:
            bits.append("gray")
        if self.images != (0, 1):
            bits.append("agentview only" if self.images == (0,) else "wrist only")
        if self.regions:
            bits.append(f"{sum(len(r) for r in self.regions.values())} patches")
        return " ".join(bits)

    def apply(self, image: np.ndarray, *, camera_key: str | None = None) -> np.ndarray:
        """Perturb one camera image; the display frame (no key) is the agent view."""
        key = camera_key or IMAGE_KEYS[0]
        if not self.active or IMAGE_KEYS.index(key) not in self.images:
            return image
        if self.regions and key not in self.regions:
            return image
        out = np.ascontiguousarray(image)
        for op, value in self.paper_ops:
            if op != "noise":
                out = perturb_image(out, op, value, key)
        if self.grayscale:
            out = np.repeat(cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)[..., None], 3, axis=2)
        if self.blur > 1:
            k = int(self.blur) | 1
            out = cv2.blur(out, (k, k))
        if self.noise > 0:
            out = perturb_image(out, "noise", self.noise, key)
        if not self.regions:
            return out
        blended = np.array(image, copy=True)
        for y0, y1, x0, x1 in self.regions[key]:
            blended[y0:y1, x0:x1] = out[y0:y1, x0:x1]
        return blended


@dataclass
class ScenePerturbation:
    """Background colour and placement jitter, applied once after each ``env.reset()``.

    A textured geom ignores ``geom_rgba``, so recolouring clears ``geom_matid`` first; the originals are kept so
    repeated resets do not compound. Jitter nudges only free joints (the manipulable objects).
    """

    background_color: tuple[float, float, float] | None = None
    placement_jitter: float = 0.0
    seed: int | None = None
    _saved: dict = field(default_factory=dict, repr=False)

    BACKGROUND_KEYS = ("floor", "wall", "table")

    @property
    def active(self) -> bool:
        return self.background_color is not None or self.placement_jitter > 0

    def describe(self) -> str:
        if not self.active:
            return "unmodified"
        bits = ["bg-colour"] if self.background_color else []
        if self.placement_jitter:
            bits.append(f"jitter={self.placement_jitter:g}m")
        return " ".join(bits)

    def apply(self, env) -> None:
        if not self.active:
            return
        sim, _ = find_sim(env)
        model = sim.model
        if not self._saved:
            self._saved = {"rgba": model.geom_rgba.copy(), "matid": model.geom_matid.copy()}
        model.geom_rgba[:] = self._saved["rgba"]
        model.geom_matid[:] = self._saved["matid"]
        if self.background_color is not None:
            names = [(model.geom_id2name(i) or "").lower() for i in range(model.ngeom)]
            background = np.array([not n.startswith(ROBOT_PREFIXES) and any(k in n for k in self.BACKGROUND_KEYS)
                                   for n in names], dtype=bool)
            model.geom_matid[background] = -1
            model.geom_rgba[background] = (*self.background_color, 1.0)
        if self.placement_jitter > 0:
            adr = np.asarray(model.jnt_qposadr)[np.asarray(model.jnt_type) == 0]  # 0 == mjJNT_FREE
            xy = np.random.default_rng(self.seed).uniform(-self.placement_jitter, self.placement_jitter, (len(adr), 2))
            sim.data.qpos[adr] += xy[:, 0]
            sim.data.qpos[adr + 1] += xy[:, 1]
        sim.forward()


def describe_shift(effects: ImageEffects, sweep: ScenePerturbation) -> list[str]:
    """Which axes are shifted, for the banner, the video caption and the measurement label."""
    out = []
    if sweep.active:
        out.append(f"SCENE ({sweep.describe()})")
    if effects.active:
        out.append(f"IMAGE ({effects.describe()})")
    return out
