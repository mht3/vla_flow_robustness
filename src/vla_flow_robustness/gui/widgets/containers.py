"""Writing GUI elements into a container after it was built.

viser resolves an element's parent from the ``with`` block active when ``add_*`` is called, so a worker thread adding an
image with no context puts it in the main panel instead of its tab. Anything that writes into a panel later therefore
holds its container and re-enters it. A handle supports one active ``with`` block at a time (hence the module-wide
lock), and a replaced element needs an explicit ``order`` or it walks to the bottom of the panel.
"""

from __future__ import annotations

import threading

_ENTER_LOCK = threading.RLock()


class ContainerWriter:
    """Mixin for widgets that add elements to a remembered container."""

    def __init__(self, gui, container=None) -> None:
        self._gui = gui
        self._container = container

    def _add(self, name: str, *args, **kwargs):
        factory = getattr(self._gui, name)
        # Inside this container's own `with` block (construction during layout) re-entering would self-nest,
        # which viser rejects.
        if self._container is None or getattr(self._container, "_container_id_restore", None) is not None:
            return factory(*args, **kwargs)
        with _ENTER_LOCK, self._container:
            return factory(*args, **kwargs)

    def add_image(self, *args, **kwargs):
        return self._add("add_image", *args, **kwargs)

    def add_html(self, *args, **kwargs):
        return self._add("add_html", *args, **kwargs)
