"""Portable single-observation NPZ inputs, independent of the simulator."""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class Frame:
    image: np.ndarray
    wrist_image: np.ndarray
    state: np.ndarray
    instruction: str

    def __post_init__(self):
        for name in ("image", "wrist_image"):
            x = getattr(self, name)
            if x.ndim != 3 or x.shape[-1] != 3 or min(x.shape[:2]) < 1 or x.dtype != np.uint8:
                raise ValueError(f"{name} must be a nonempty uint8 RGB image [height, width, 3]")
        if self.state.shape != (8,) or not np.isfinite(self.state).all():
            raise ValueError("state must contain eight finite values in the checkpoint's raw state order")
        if not isinstance(self.instruction, str) or not self.instruction.strip():
            raise ValueError("instruction must be a nonempty string")

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            required = {"image", "wrist_image", "state", "instruction"}
            if not required.issubset(f.files):
                raise ValueError(f"Frame is missing keys: {sorted(required - set(f.files))}")
            instruction = f["instruction"]
            if instruction.shape != () or instruction.dtype.kind != "U":
                raise ValueError("instruction must be a scalar Unicode string")
            return cls(f["image"], f["wrist_image"], np.asarray(f["state"], dtype=np.float32), str(instruction.item()))

    def observe(self, policy, checkpoint, dataset="libero"):
        if dataset == "droid":
            from .models.droid import observe
            return observe(self, checkpoint, policy.device, policy.config.tokenizer_max_length)
        batch = {"observation.images.image": torch.from_numpy(self.image.copy()).permute(2, 0, 1).float() / 255,
                 "observation.images.image2": torch.from_numpy(self.wrist_image.copy()).permute(2, 0, 1).float() / 255,
                 "observation.state": torch.from_numpy(self.state.copy()), "task": self.instruction}
        return policy.observe(batch)

    def check_visual_pair(self, other):
        if self.instruction != other.instruction or not np.array_equal(self.state, other.state):
            raise ValueError("Visual perturbation analysis requires identical state and instruction")
        if self.image.shape != other.image.shape or self.wrist_image.shape != other.wrist_image.shape:
            raise ValueError("Clean and perturbed camera image shapes must match")
