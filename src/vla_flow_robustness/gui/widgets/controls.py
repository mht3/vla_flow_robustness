"""Section headings, status line, shift banner and history.

viser's ``add_markdown`` content can be reassigned but refuses raw ``<div>``; ``add_html`` renders styled HTML but has
no settable content. Rich and dynamic therefore means remove-and-re-add at a fixed ``order`` (:class:`HtmlText`), and
the status line, which updates every rollout frame, stays plain Markdown.
"""

from __future__ import annotations

import threading
import time
from collections import deque

from ..common import theme
from .containers import ContainerWriter


def section(gui, title: str, *, sub: str | None = None, expand: bool = True):
    folder = gui.add_folder(title.upper(), expand_by_default=expand)
    if sub:
        with folder:
            gui.add_html(theme.note(sub))
    return folder


class HtmlText(ContainerWriter):
    """Styled HTML that can be updated, by replacing itself in place."""

    def __init__(self, gui, container, content: str = "", *, order: float | None = None):
        super().__init__(gui, container)
        self._order = order
        self._content = content
        # A slider callback and a worker job both reach set(); unguarded, both remove the same handle and one
        # replacement is orphaned in the panel.
        self._lock = threading.Lock()
        self._handle = self.add_html(content, order=order)

    def set(self, content: str) -> None:
        with self._lock:
            if content == self._content:
                return
            self._content = content
            old = self._handle
            self._handle = self.add_html(content, order=self._order)
        old.remove()


class StatusLine:
    TONES = {"muted": "", "ok": "OK ", "danger": "! ", "accent": ""}

    def __init__(self, gui, initial: str = "ready", *, order: float | None = None) -> None:
        self._handle = gui.add_markdown(f"`{initial}`", order=order)

    def set(self, text: str, tone: str = "muted") -> None:
        # Markdown code spans cannot contain a backtick.
        self._handle.content = f"`{self.TONES.get(tone, '')}{str(text).replace('`', chr(39))}`"


class Banner:
    """Which axes are shifted, in red, or a green in-distribution note."""

    def __init__(self, gui, container=None, *, order: float | None = None) -> None:
        self._text = HtmlText(gui, container, theme.banner("IN DISTRIBUTION", tone="ok"), order=order)

    def set(self, axes: list[str]) -> None:
        if not axes:
            self._text.set(theme.banner("IN DISTRIBUTION", tone="ok"))
        else:
            joined = " &nbsp;&middot;&nbsp; ".join(_escape(a) for a in axes)
            self._text.set(theme.banner(f"SHIFTED &nbsp;&middot;&nbsp; {joined}"))


class History:
    """A short scrollback of what was run, newest first."""

    def __init__(self, gui, container=None, *, limit: int = 40) -> None:
        self._lines: deque[str] = deque(maxlen=limit)
        self._text = HtmlText(gui, container, self._render())

    def add(self, text: str) -> None:
        self._lines.appendleft(f"{time.strftime('%H:%M:%S')}  {text}")
        self._text.set(self._render())

    def _render(self) -> str:
        if not self._lines:
            return theme.note("nothing run yet")
        rows = "".join(f"<div style='white-space:pre-wrap;padding:1px 0'>{_escape(line)}</div>"
                       for line in self._lines)
        return ("<div style='font-family:ui-monospace,monospace;font-size:0.68rem;line-height:1.45;"
                f"color:{theme.INK};max-height:280px;overflow-y:auto'>{rows}</div>")


def _escape(text: str) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
