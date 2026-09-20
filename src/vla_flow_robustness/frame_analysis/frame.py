"""One saved LIBERO frame, re-rendered from its simulator state so that camera edits share the renderer path."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..perturbations import apply, rotated_camera
from ..sim.libero import to_policy_batch
from ..sim.session import LiberoSession

FRAMES = Path(__file__).resolve().parent / "frames"
BASE_SEED = 1000


@dataclass(frozen=True)
class StudyFrame:
    suite: str
    task: int
    trial: int
    step: int
    instruction: str
    sim_state: np.ndarray

    @classmethod
    def load(cls, name="object_t5_step40"):
        f = np.load(FRAMES / f"{name}.npz")
        return cls(str(f["suite"]), int(f["task"]), int(f["trial"]), int(f["step"]), str(f["instruction"]),
                   f["sim_state"])


class FrameScene:
    """The simulator held at a StudyFrame; renders the clean frame and perturbed versions of it."""

    def __init__(self, frame, size=256):
        self.frame = frame
        self.session = LiberoSession(height=size, width=size)
        self.session.ensure(frame.suite, frame.task)
        self.session.env.init_state_id = 0
        self.session.reset(seed=BASE_SEED + frame.trial)
        self.sim = self.session.handles.sim

    def render(self, camera="agentview", degrees=0.0, axis="yaw"):
        """Raw observation with one camera rotated; 0 degrees is the clean frame."""
        s = self.session
        with s.gl_owned(), rotated_camera(s.handles.model, camera, degrees, axis):
            self.sim.set_state_from_flattened(np.asarray(self.frame.sim_state))
            self.sim.forward()
            return s.read_observation()

    def batch(self, obs):
        """Raw observation -> the LeRobot batch the policy preprocessor takes."""
        return to_policy_batch(obs, self.session.env_pre, self.frame.instruction)

    def perturbed(self, clean, condition):
        """The raw observation a condition feeds the policy."""
        if condition["op"] == "camera":
            return self.render(condition["camera"], condition["level"])
        out = dict(clean)
        out["pixels"] = apply(clean["pixels"], condition["op"], condition["level"], condition["images"])
        return out

    def close(self):
        self.session.close()

