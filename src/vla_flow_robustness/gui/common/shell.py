"""The frame the viewer hangs its content on: header, controls docked left, results docked right, status line,
shift banner, progress bar, job runner and shutdown."""

from __future__ import annotations

import threading
import webbrowser
from collections.abc import Callable

import viser

from ..widgets.controls import Banner, History, HtmlText, StatusLine
from . import theme
from .args import Options
from .jobs import JobRunner

READY_MARKER = "VISER-READY"


class AppShell:
    def __init__(self, options: Options) -> None:
        self.options = options
        self.server = viser.ViserServer(host=options.host, port=options.port,
                                        label=f"{theme.PRODUCT} - {theme.TITLE}", verbose=False)
        theme.apply(self.server)
        gui = self.gui = self.server.gui
        gui.main_panel.dock_left()
        gui.main_panel.set_width(360)

        # Negative orders pin the chrome above whatever the app adds later, also when the banner replaces itself.
        self._header = HtmlText(gui, None, self._header_html(theme.BLURB), order=-30.0)
        self.banner = Banner(gui, order=-20.0)
        self.status = StatusLine(gui, order=-10.0)
        self._progress = gui.add_progress_bar(0.0, visible=False, color=theme.ACCENT_RGB, order=-5.0)

        self.results_panel = gui.add_panel(order=1)
        self.results_panel.dock_right()
        self.results_panel.set_width(760)

        self.jobs = JobRunner(on_status=lambda text: self.status.set(text, "accent"), on_busy=self._on_busy,
                              on_reject=self._on_reject, on_error=self._on_error, on_fraction=self._on_fraction)
        self._busy_hooks: list[Callable[[bool], None]] = []
        self._shutdown_hooks: list[Callable[[], None]] = []
        self._stopping = threading.Event()
        self._failed: str | None = None
        self.history: History | None = None

    def _header_html(self, subtitle: str) -> str:
        return (
            f"<div style='font-size:0.95rem;font-weight:700;color:{theme.INK}'>{theme.TITLE}</div>"
            f"<div style='font-size:0.7rem;color:{theme.ACCENT};font-weight:600;letter-spacing:0.06em;"
            f"margin-top:1px'>{theme.BADGE}</div>"
            f"<div style='font-size:0.7rem;color:{theme.MUTED};margin-top:6px'>{subtitle}</div>"
            f"<div style='font-size:0.66rem;color:{theme.MUTED};margin-top:4px;font-family:ui-monospace,monospace'>"
            f"{self.options.checkpoint_label} &nbsp;·&nbsp; {self.options.dtype or 'checkpoint dtype'}</div>"
        )

    def set_subtitle(self, text: str) -> None:
        self._header.set(self._header_html(text))

    def results_tab(self, label: str, icon: str | None = None):
        return self.results_panel.add_tab(label, icon)

    def on_busy(self, hook: Callable[[bool], None]) -> None:
        self._busy_hooks.append(hook)

    def _on_busy(self, busy: bool) -> None:
        if busy:
            self._failed = None
        for hook in self._busy_hooks:
            try:
                hook(busy)
            except Exception:  # noqa: BLE001 - one bad hook must not wedge the app
                pass
        # The runner calls this after on_error, so a failed job keeps its message instead of a flat "ready".
        if not busy and self._failed is None:
            self.status.set("ready")

    def _on_reject(self, name: str, busy_with: str) -> None:
        self.status.set(f"{name} ignored - {busy_with} is still running", "danger")

    def _on_error(self, name: str, exc: BaseException) -> None:
        self._failed = name
        self.status.set(f"{name} failed - {type(exc).__name__}: {exc}", "danger")
        if self.history:
            self.history.add(f"ERROR {name}: {type(exc).__name__}: {exc}")

    def _on_fraction(self, value: float | None) -> None:
        if value is None:
            self._progress.visible = False
            return
        self._progress.value = float(max(0.0, min(1.0, value)) * 100.0)
        self._progress.visible = True

    def on_shutdown(self, hook: Callable[[], None]) -> None:
        self._shutdown_hooks.append(hook)

    @property
    def url(self) -> str:
        return f"http://{self.options.host}:{self.server.get_port()}"

    def run(self) -> None:
        print(f"\n  {theme.PRODUCT} - {theme.TITLE}\n\n  open  {self.url}\n", flush=True)
        # Printed once the app is built; the port opens long before the LIBERO scene is ready.
        print(f"{READY_MARKER} {self.url}", flush=True)
        if self.options.share:
            try:
                print(f"  share {self.server.request_share_url()}\n", flush=True)
            except Exception as exc:  # noqa: BLE001 - a share URL is a convenience
                print(f"  share URL unavailable: {exc}\n", flush=True)
        if self.options.open_browser:
            threading.Timer(1.0, lambda: webbrowser.open(self.url)).start()
        try:
            self.server.sleep_forever()
        except KeyboardInterrupt:
            print("\n  stopping ...", flush=True)
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        if self._stopping.is_set():
            return
        self._stopping.set()
        self.jobs.shutdown()
        for hook in self._shutdown_hooks:
            try:
                hook()
            except Exception:  # noqa: BLE001 - keep tearing down
                pass
        try:
            self.server.stop()
        except Exception:  # noqa: BLE001
            pass
