"""LIBERO envs and closed-loop episodes through lerobot's own observation path.

``LiberoProcessorStep`` (the env preprocessor) builds the 8-dim state and flips the images to the
``HuggingFaceVLA/libero`` convention, so nothing here can drift from how the checkpoint was trained.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import torch
from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
from lerobot.envs.utils import preprocess_observation

from .handles import find_sim


class RolloutDirective(Enum):
    REPLAN = "replan"
    """Discard the rest of the action chunk and infer a fresh one at the next step."""


@dataclass
class RolloutResult:
    task: str
    success: bool
    steps: int
    terminated: bool
    elapsed_seconds: float
    frames: list[np.ndarray] = field(default_factory=list)
    actions: list[np.ndarray] = field(default_factory=list)


def make_libero(suite: str, task_id: int, *, height: int = 256, width: int = 256):
    """One LIBERO task as a plain (non-vectorized) env, plus its env preprocessor."""
    # Imported here: importing libero asks on stdin for its paths unless sim.config.write_config ran first.
    import libero.libero
    from lerobot.envs.libero import LiberoEnv, _get_suite

    assets = os.environ.get("LIBERO_ASSETS")
    if assets:  # bundled meshes and textures; otherwise LIBERO downloads them into ~/.cache/libero
        libero.libero._assets_path_cache = assets
    cfg = LiberoEnvConfig(task=suite, task_ids=[task_id], observation_height=height, observation_width=width)
    env = LiberoEnv(task_suite=_get_suite(suite), task_id=task_id, task_suite_name=suite, obs_type=cfg.obs_type,
                    observation_height=height, observation_width=width, control_freq=cfg.fps,
                    control_mode=cfg.control_mode)
    env_pre, _ = cfg.get_env_processors()
    return env, env_pre


def upright(raw_image: np.ndarray) -> np.ndarray:
    """Raw robosuite camera buffer (OpenGL's bottom-up rows) -> the orientation the 3D viewport shows."""
    return np.ascontiguousarray(np.asarray(raw_image)[::-1])


def display_frame(env, obs_perturb=None) -> np.ndarray:
    """One upright agent-view frame, perturbed like the policy's input.

    lerobot's ``render()`` returns ``raw[::-1, ::-1]``; the perturbation is applied to the raw buffer because a
    patch-scoped region is in raw row/column order.
    """
    raw = np.asarray(env.render())[::-1, ::-1]
    if obs_perturb is not None and obs_perturb.active:
        raw = obs_perturb.apply(raw)
    return upright(raw)


def to_policy_batch(obs, env_pre, task_description: str, obs_perturb=None) -> dict:
    """LIBERO observation -> the raw batch the policy preprocessor expects, through lerobot's own env processors."""
    obs = _perturbed(obs, obs_perturb)
    batch = dict(env_pre(preprocess_observation(_batched(obs))))
    batch["task"] = [task_description]
    return batch


def _perturbed(obs, obs_perturb):
    if obs_perturb is None or not obs_perturb.active or "pixels" not in obs:
        return obs
    return {**obs, "pixels": {k: obs_perturb.apply(np.asarray(v), camera_key=k) for k, v in obs["pixels"].items()}}


def _batched(obs):
    """Add the batch dim to the nested ``robot_state``, which ``preprocess_observation`` passes through untouched and
    ``LiberoProcessorStep`` needs as ``(B, ...)`` (lerobot's own eval only runs vectorized envs)."""

    def rec(v):
        if isinstance(v, dict):
            return {k: rec(x) for k, x in v.items()}
        return v[None, ...] if isinstance(v, np.ndarray) else v

    return {**obs, "robot_state": rec(obs["robot_state"])} if "robot_state" in obs else obs


@torch.no_grad()
def rollout(policy, env, env_pre, *, seed: int, instruction: Callable[[], str],
            on_replan: Callable[[int, dict], bool], on_step: Callable[[int], object], obs_perturb=None,
            after_reset: Callable[[object], None] | None = None, record: bool = False) -> RolloutResult:
    """Run one episode of ``policy`` (a ``models.pi05.Policy``) until the env terminates or a callback stops it.

    Args:
        instruction: Resolved at every action-chunk boundary, so a paused episode can take a new command.
        on_replan: ``(step, batch)`` at every chunk boundary, with the raw batch about to be acted on. False stops.
        on_step: ``(step)`` after every env step. False stops; ``RolloutDirective.REPLAN`` discards the chunk.
        obs_perturb: Applied to the camera images the policy sees and to the recorded frames.
        after_reset: ``(env)`` right after the episode's reset, which rebuilds the sim, before the first observation.
        record: Keep a display frame per step in ``RolloutResult.frames``.
    """
    obs, _ = env.reset(seed=seed)
    if after_reset is not None:
        after_reset(env)
        # robosuite caches observables until the sim steps, and the edits did not step it.
        obs = env._format_raw_obs(find_sim(env)[1]._get_observations(force_update=True))
    policy.policy.reset()

    frames: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    queue: list[np.ndarray] = []
    success = terminated = False
    step = 0
    started = time.monotonic()
    while step < env._max_episode_steps:
        if not queue:
            batch = to_policy_batch(obs, env_pre, instruction().strip() or env.task_description, obs_perturb)
            if on_replan(step, batch) is False:
                break
            chunk = policy.policy.predict_action_chunk(policy.preprocessor(batch))
            queue = list(policy.postprocessor(chunk)[0].float().cpu().numpy()[:policy.config.n_action_steps])

        actions.append(np.asarray(queue.pop(0), dtype=np.float32))
        obs, _, env_terminated, truncated, info = env.step(actions[-1])
        step += 1
        if record:
            frames.append(display_frame(env, obs_perturb))
        success = success or bool(info.get("is_success", False))
        terminated = bool(env_terminated or truncated)
        directive = on_step(step)
        if terminated or directive is False:
            break
        if directive is RolloutDirective.REPLAN:
            queue.clear()

    return RolloutResult(task=env.task_description, success=success, steps=step, terminated=terminated,
                         elapsed_seconds=time.monotonic() - started, frames=frames, actions=actions)
