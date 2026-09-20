"""One live episode, streamed into the viewport, and its video."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from ...sim.libero import rollout


def completion_status(result, out_of_time: bool) -> str:
    reason = ("duration limit reached" if out_of_time
              else "environment terminated" if result.terminated else "finished")
    return f"{reason} — success observed" if result.success else reason


def run_episode(policy, session, *, viewport, progress, instruction: Callable[[], str], obs_perturb, scene_perturb,
                seed: int, animate: bool, record: bool, step_control: Callable[[], object],
                on_policy_input: Callable[[int, object], None], fps: float = 30.0):
    """``sim.libero.rollout`` on the session's env.

    Its reset rebuilds the robosuite sim, wiping the scene edits and leaving the viewport on a dead ``MjData``: the
    edits and the sweep are replayed right after that reset, and the handles are re-resolved at the first replan.
    """
    resynced = False
    last_push = 0.0

    def ensure_resynced() -> None:
        nonlocal resynced
        if not resynced:
            session.resync()
            viewport.session = session
            resynced = True

    def after_reset(env) -> None:
        if session.scene.active:
            session.resync(reapply=True)
        if scene_perturb is not None:
            scene_perturb.apply(env)

    def on_replan(step, batch) -> bool:
        if progress.cancelled:
            return False
        ensure_resynced()
        on_policy_input(step, policy.observe(batch))
        return True

    def on_step(step):
        nonlocal last_push
        if progress.cancelled:
            return False
        if animate:
            ensure_resynced()
            # Only pose arrays cross the wire, but there is no point sending more than the browser can draw.
            now = time.perf_counter()
            if now - last_push >= 1.0 / fps:
                viewport.sync()
                last_push = now
        return step_control()

    # robosuite's EGL context is current on one thread only; without this every image the episode renders is noise.
    with session.gl_owned():
        result = rollout(policy, session.env, session.env_pre, seed=seed, instruction=instruction,
                         on_replan=on_replan, on_step=on_step, obs_perturb=obs_perturb, after_reset=after_reset,
                         record=record)
    session.resync()
    session.read_observation()
    viewport.session = session
    viewport.sync()
    return result


def write_video(frames: list[np.ndarray], path: str | Path, *, fps: int = 20) -> Path:
    """RGB frames -> an mp4 (LIBERO's control rate is 20 Hz)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"could not open {path} for writing")
    try:
        for frame in frames:
            writer.write(cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    return path
