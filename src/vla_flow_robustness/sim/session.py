"""One LIBERO env held open across interactions, plus the scene edits applied to it.

Every simulator touch goes through ``LiberoSession.lock`` (reentrant: the methods call each other). viser runs GUI
callbacks on a thread pool and robosuite renders every camera through one offscreen EGL context, so unserialised
handlers render mid-restore or read a framebuffer another thread is drawing into (black or torn images).
"""

from __future__ import annotations

import contextlib
import threading

from .handles import Handles, find_sim, raw_handles
from .libero import make_libero, to_policy_batch
from .scene import SceneIntervention


class _GLContextOwner:
    """Hands robosuite's offscreen EGL context to whichever thread is rendering.

    An EGL context is current on at most one thread, and robosuite makes it current once, on the thread that built
    the env. A render from any other thread raises nothing and reads back noise, which is then fed to the policy. So
    the holder releases the context and the thread about to render makes it current.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._depth = 0
        self._held_by: int | None = None

    @staticmethod
    def _context_of(env):
        """robosuite's offscreen EGL context, or None before the first reset or without EGL."""
        try:
            ctx = find_sim(env)[0]._render_context_offscreen.gl_ctx
        except Exception:  # noqa: BLE001 - no render context yet, or not robosuite
            return None
        return ctx if hasattr(ctx, "make_current") else None

    @staticmethod
    def release() -> None:
        """Detach the EGL context from this thread so another may take it."""
        try:  # imported here: both exist only in an EGL build
            import robosuite.renderers.context.egl_context as egl_context
            from mujoco.egl import egl_ext as EGL
        except Exception:  # noqa: BLE001 - osmesa/glfw build: nothing to release
            return
        display = getattr(egl_context, "EGL_DISPLAY", None)
        if display is not None:
            EGL.eglMakeCurrent(display, EGL.EGL_NO_SURFACE, EGL.EGL_NO_SURFACE, EGL.EGL_NO_CONTEXT)

    @contextlib.contextmanager
    def owned(self, env):
        ctx = None if env is None else self._context_of(env)
        if ctx is None:
            yield
            return
        with self._lock:
            if not (self._depth > 0 and self._held_by == threading.get_ident()):
                ctx.make_current()
                self._held_by = threading.get_ident()
            self._depth += 1
            try:
                yield
            finally:
                self._depth -= 1
                if self._depth == 0:
                    self._held_by = None
                    self.release()


class LiberoSession:
    """A cached env per ``(suite, task_id)``, rebuilt only when the task changes, plus its scene edits."""

    def __init__(self, *, height: int = 256, width: int = 256) -> None:
        self.height = height
        self.width = width
        self._bundle: tuple | None = None
        self._key: tuple[str, int] | None = None
        self._handles: Handles | None = None
        self._scene: SceneIntervention | None = None
        self._last_obs: dict | None = None
        self.lock = threading.RLock()
        self._gl = _GLContextOwner()

    def gl_owned(self):
        """Take the offscreen GL context for this thread, for anything that renders through the raw env."""
        return self._gl.owned(self._bundle[0] if self._bundle else None)

    # -- lifecycle --------------------------------------------------------- #

    def ensure(self, suite: str, task_id: int, *, seed: int = 0) -> None:
        """Make ``(suite, task_id)`` current, rebuilding only if it changed."""
        with self.lock:
            key = (suite, int(task_id))
            if self._key == key and self._bundle is not None:
                return
            self.close()
            self._bundle = make_libero(suite, task_id, height=self.height, width=self.width)
            self._key = key
            # Building the env left its context current on this thread; the next renderer is usually another one.
            self._gl.release()
            self.reset(seed=seed, fresh=True)

    def reset(self, *, seed: int = 0, fresh: bool = False) -> dict:
        """Reset the episode and replay the scene edits onto the sim the reset rebuilt."""
        with self.lock, self._gl.owned(self.env):
            self.env.reset(seed=seed)
            self._handles = raw_handles(self.env)
            if fresh or self._scene is None:
                self._scene = SceneIntervention(self._handles)
            else:
                self._scene.rebind(self._handles)
            return self.read_observation()

    def resync(self, *, reapply: bool = False) -> None:
        """Re-resolve the MuJoCo handles after something else reset the env (which rebuilds the sim).

        ``reapply`` also replays the scene edits onto the rebuilt sim.
        """
        with self.lock:
            self._handles = raw_handles(self.env)
            if self._scene is None:
                return
            if reapply:
                self._scene.rebind(self._handles)
            else:
                self._scene.handles = self._handles

    def close(self) -> None:
        with self.lock:
            if self._bundle is not None:
                with contextlib.suppress(Exception):  # teardown must not mask a real error
                    self._bundle[0].close()
            self._bundle = self._key = self._handles = self._scene = self._last_obs = None

    # -- accessors --------------------------------------------------------- #

    @property
    def ready(self) -> bool:
        return self._bundle is not None

    @property
    def env(self):
        if self._bundle is None:
            raise RuntimeError("no environment; call ensure() first")
        return self._bundle[0]

    @property
    def env_pre(self):
        return self._bundle[1]

    @property
    def handles(self) -> Handles:
        if self._handles is None:
            raise RuntimeError("no MuJoCo handles; call ensure() first")
        return self._handles

    @property
    def scene(self) -> SceneIntervention:
        if self._scene is None:
            raise RuntimeError("no scene; call ensure() first")
        return self._scene

    @property
    def task_description(self) -> str:
        return self.env.task_description

    @property
    def suite(self) -> str:
        return self._key[0] if self._key else ""

    @property
    def task_id(self) -> int:
        return self._key[1] if self._key else 0

    # -- observation ------------------------------------------------------- #

    def read_observation(self) -> dict:
        """Re-read the simulator now.

        ``force_update=True`` is load-bearing: robosuite caches observables until the sim steps, and a scene edit
        sets state without stepping, so the default would return the frame from before the edit.
        """
        with self.lock, self._gl.owned(self.env):
            obs = self.env._format_raw_obs(self.handles.robo_env._get_observations(force_update=True))
            self._last_obs = obs
            return obs

    def policy_batch(self, *, instruction: str | None = None, obs_perturb=None) -> dict:
        """The raw LeRobot batch for the last observation read."""
        with self.lock:
            obs = self._last_obs if self._last_obs is not None else self.read_observation()
            return to_policy_batch(obs, self.env_pre, instruction or self.task_description, obs_perturb)

    def apply_scene(self) -> dict:
        """Realise the pending scene edits and re-read the observation."""
        with self.lock, self._gl.owned(self.env):
            self.scene.apply()
            return self.read_observation()

