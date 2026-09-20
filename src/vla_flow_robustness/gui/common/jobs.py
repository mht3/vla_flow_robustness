"""Background jobs for the viewer: one at a time, cancellable, with debounced sliders.

A refused job is reported through ``on_reject`` rather than dropped silently; every job gets a :class:`Progress` and
is expected to ``check()`` at its loop boundaries so Stop reaches it; :meth:`JobRunner.debounce` runs only the trailing
value of a slider drag. viser is safe to touch from any thread, so jobs write to GUI handles directly.
"""

from __future__ import annotations

import threading
import traceback
from collections.abc import Callable
from typing import Any


class Cancelled(RuntimeError):
    """Raised inside a job when the user asked it to stop."""


class Progress:
    """A job's handle back to the UI: status text, a fraction, and cancellation."""

    def __init__(self, name: str, stop: threading.Event, runner: JobRunner) -> None:
        self.name = name
        self._stop = stop
        self._runner = runner

    @property
    def cancelled(self) -> bool:
        return self._stop.is_set()

    def check(self) -> None:
        """Abort the job if the user pressed Stop. Call at loop boundaries."""
        if self._stop.is_set():
            raise Cancelled(self.name)

    def status(self, text: str) -> None:
        self._runner._emit_status(f"{self.name}: {text}")

    def fraction(self, value: float | None) -> None:
        self._runner._emit_fraction(value)


class JobRunner:
    """Serialises background work for one app.

    Args:
        on_status: called with a one-line status string, from any thread.
        on_busy: called with True when a job starts and False when it ends.
        on_reject: called when a job is refused because another is running.
        on_error: called with (name, exception) when a job raises.
        on_fraction: called with 0..1 progress, or None to clear.
    """

    def __init__(
        self,
        *,
        on_status: Callable[[str], None] | None = None,
        on_busy: Callable[[bool], None] | None = None,
        on_reject: Callable[[str, str], None] | None = None,
        on_error: Callable[[str, BaseException], None] | None = None,
        on_fraction: Callable[[float | None], None] | None = None,
    ) -> None:
        self._on_status = on_status
        self._on_busy = on_busy
        self._on_reject = on_reject
        self._on_error = on_error
        self._on_fraction = on_fraction

        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._finishing: threading.Thread | None = None
        self._current: str | None = None
        self._stop = threading.Event()
        self._timers: dict[str, threading.Timer] = {}
        self._closed = False

    # -- state ------------------------------------------------------------- #

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    @property
    def current(self) -> str | None:
        with self._lock:
            return self._current

    # -- submission -------------------------------------------------------- #

    def submit(
        self,
        name: str,
        fn: Callable[[Progress], Any],
        *,
        on_done: Callable[[Any], None] | None = None,
        on_cancel: Callable[[Any], None] | None = None,
    ) -> bool:
        """Start ``fn`` on the worker thread. False (and a visible reason) if busy."""
        with self._lock:
            if self._closed:
                return False
            running = self._thread is not None and self._thread.is_alive()
            # A finished job's on_done callback still runs on its thread after
            # `busy` turns False (so previews it triggers are not refused). A
            # second job must not start until that callback returns: two
            # scene-rebuild callbacks racing created viser nodes with identical
            # names, and the loser's handles came back "removed".
            finishing = (self._finishing is not None and self._finishing.is_alive()
                         and self._finishing is not threading.current_thread())
            if running or finishing:
                busy_with = self._current or "another job"
                if self._on_reject:
                    self._on_reject(name, busy_with)
                return False
            self._stop = threading.Event()
            self._current = name
            progress = Progress(name, self._stop, self)
            thread = threading.Thread(
                target=self._run, args=(name, fn, progress, on_done, on_cancel),
                name=f"job-{name}", daemon=True,
            )
            self._thread = thread
        if self._on_busy:
            self._on_busy(True)
        thread.start()
        return True

    def _run(self, name, fn, progress, on_done, on_cancel) -> None:
        result, completed = None, False
        try:
            result = fn(progress)
            completed = not progress.cancelled
        except Cancelled:
            self._emit_status(f"{name}: stopped")
        except BaseException as exc:  # noqa: BLE001 - a GUI must not die with its job
            self._report(name, exc)
        finally:
            with self._lock:
                self._thread = None
                self._finishing = threading.current_thread()
                self._current = None
            self._emit_fraction(None)
            if self._on_busy:
                self._on_busy(False)

        # After the busy hooks, deliberately. The shell resets the status line
        # when a job ends, so a completion message written before that would be
        # overwritten by a bland "ready" and the user would never see the result.
        if completed and on_done is not None:
            try:
                on_done(result)
            except BaseException as exc:  # noqa: BLE001
                self._report(name, exc)
        elif progress.cancelled and on_cancel is not None:
            try:
                on_cancel(result)
            except BaseException as exc:  # noqa: BLE001
                self._report(name, exc)

    def _report(self, name: str, exc: BaseException) -> None:
        traceback.print_exc()
        if self._on_error:
            self._on_error(name, exc)
        else:
            self._emit_status(f"{name}: {type(exc).__name__}: {exc}")

    def cancel(self) -> bool:
        """Ask the running job to stop. It stops at its next ``check()``."""
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                return False
            self._stop.set()
        self._emit_status(f"{self._current or 'job'}: stopping ...")
        return True

    # -- debounce ---------------------------------------------------------- #

    def debounce(self, key: str, delay: float, fn: Callable[[], None]) -> None:
        """Run ``fn`` once, ``delay`` seconds after the last call for ``key``."""
        with self._lock:
            if self._closed:
                return
            existing = self._timers.pop(key, None)
        if existing is not None:
            existing.cancel()

        def fire() -> None:
            with self._lock:
                self._timers.pop(key, None)
            fn()

        timer = threading.Timer(delay, fire)
        timer.daemon = True
        with self._lock:
            self._timers[key] = timer
        timer.start()

    # -- teardown ---------------------------------------------------------- #

    def shutdown(self, timeout: float = 5.0) -> None:
        with self._lock:
            self._closed = True
            timers = list(self._timers.values())
            self._timers.clear()
            thread = self._thread
        for timer in timers:
            timer.cancel()
        self._stop.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    # -- internals --------------------------------------------------------- #

    def _emit_status(self, text: str) -> None:
        if self._on_status:
            self._on_status(text)

    def _emit_fraction(self, value: float | None) -> None:
        if self._on_fraction:
            self._on_fraction(value)
