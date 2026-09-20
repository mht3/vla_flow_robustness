"""The Watch tab's camera panel: the policy's inputs for the current action chunk, replaced in place."""

from __future__ import annotations

import threading

import numpy as np

from ..common import theme
from ..widgets.containers import ContainerWriter


class LiveCameras(ContainerWriter):
    def __init__(self, gui, container=None, *, scale: int = 1) -> None:
        super().__init__(gui, container)
        # Nearest-neighbour magnification of the 224 px tensors, for display only.
        self.scale = max(1, int(scale))
        self._handles: list = []
        self._labels: list[str] = []
        self._caption = None
        self._caption_note: str | None = None
        self._lock = threading.Lock()

    def _enlarge(self, image: np.ndarray) -> np.ndarray:
        return np.repeat(np.repeat(image, self.scale, axis=0), self.scale, axis=1)

    def show(self, images: list[np.ndarray], labels: list[str], note: str | None = None) -> None:
        with self._lock:
            images = [self._enlarge(np.asarray(img)) for img in images]
            if len(self._handles) == len(images) and self._labels == list(labels):
                for handle, image in zip(self._handles, images, strict=True):
                    handle.image = image
            else:
                old = self._handles
                self._handles = [self.add_image(image, label=name, order=float(i))
                                 for i, (image, name) in enumerate(zip(images, labels, strict=True), start=1)]
                self._labels = list(labels)
                for handle in old:
                    _remove(handle)
            self._set_note(note)

    def set_note(self, note: str | None) -> None:
        with self._lock:
            self._set_note(note)

    def _set_note(self, note: str | None) -> None:
        if note == self._caption_note:
            return
        if self._caption is not None:
            _remove(self._caption)
            self._caption = None
        if note:
            self._caption = self.add_html(theme.note(note), order=100.0)
        self._caption_note = note


def _remove(handle) -> None:
    try:
        handle.remove()
    except RuntimeError:
        pass
