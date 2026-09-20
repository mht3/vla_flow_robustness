"""Pausing a live rollout between actions, and running work on the rollout's thread while it is paused."""

from __future__ import annotations

import queue
import threading
import time

from ...sim.libero import RolloutDirective


class RolloutGate:
    """The rollout thread owns MuJoCo and its render context, so a measurement of the paused frame runs there, and
    the episode then resumes from exactly where it stopped.

    ``pause_at`` pauses after that many environment steps. ``budget_s`` limits the episode in running time, so a long
    paused measurement does not use it up.
    """

    def __init__(self, instruction: str, *, pause_at: int | None, budget_s: float, on_auto_pause) -> None:
        self._lock = threading.Lock()
        self._instruction = instruction
        self._paused = threading.Event()
        self._wakeup = threading.Event()
        self._replan = False
        self._tasks: queue.Queue = queue.Queue()
        self.steps = 0
        self.pause_at = pause_at
        self.budget_s = budget_s
        self.out_of_time = False
        self.on_auto_pause = on_auto_pause
        self._active_s = 0.0
        self._last: float | None = None

    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    @property
    def instruction(self) -> str:
        with self._lock:
            return self._instruction

    def set_instruction(self, instruction: str) -> None:
        with self._lock:
            self._instruction = instruction

    def pause(self) -> None:
        self._paused.set()
        self._wakeup.clear()

    def resume(self, instruction: str) -> None:
        with self._lock:
            self._instruction = instruction
            self._replan = True
        self._paused.clear()
        self._wakeup.set()

    def run_while_paused(self, fn) -> bool:
        if not self.paused:
            return False
        self._tasks.put(fn)
        self._wakeup.set()
        return True

    def wait(self, progress):
        """Called after every environment step; blocks while paused. Resuming always requests a fresh chunk."""
        if self._last is not None:
            self._active_s += time.monotonic() - self._last
        self.steps += 1
        progress.fraction(min(self._active_s / self.budget_s, 1.0))
        if self.steps == self.pause_at and not self.paused:
            self.pause()
            self.on_auto_pause(self.steps)
        waited = False
        while self._paused.is_set():
            waited = True
            if progress.cancelled:
                return False
            try:
                task = self._tasks.get_nowait()
            except queue.Empty:
                # run_while_paused() sets the event to cut this wait short; clear it so an idle pause polls.
                if self._wakeup.wait(0.1) and self._paused.is_set():
                    self._wakeup.clear()
                continue
            task(progress)
        self._last = time.monotonic()
        if progress.cancelled:
            return False
        if self._active_s >= self.budget_s:
            self.out_of_time = True
            return False
        with self._lock:
            replan, self._replan = self._replan, False
        return RolloutDirective.REPLAN if waited or replan else True
