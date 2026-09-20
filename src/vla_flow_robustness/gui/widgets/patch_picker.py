"""The patch mask: which SigLIP patches of the policy cameras an image effect is confined to.

viser's panel images carry no click event; only a 3D scene node reports a ray. So each camera's grid is an annotated
preview in the results panel and, in pick mode, a clickable plane in the 3D view, which exists only while pick mode
is on (it would otherwise float in front of the robot, which is hidden meanwhile).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ...perturbations import IMAGE_KEYS
from ..common import theme
from ..rendering.feeds import policy_views
from ..rendering.patch_geometry import (
    PATCH_VIEW,
    grid_geometry,
    patch_at,
    patch_bbox_in_raw_image,
    patch_from_display,
    plane_hit_uv,
    plane_wxyz,
)
from ..rendering.patches import annotate
from .containers import ContainerWriter
from .controls import HtmlText


class PatchGridPicker(ContainerWriter):
    """One camera's grid: the annotated preview and, in pick mode, the clickable plane in ``scene``."""

    def __init__(self, gui, container, *, camera_index: int, on_pick: Callable[[int, int], None], scene) -> None:
        super().__init__(gui, container)
        self.camera_index = camera_index
        self.on_pick = on_pick
        self._scene = scene
        self._image_handle = None
        self._plane_handle = None
        self._plane_pose: tuple | None = None
        self._last: tuple | None = None  # (annotated image, rows, cols)

    def show(self, image: np.ndarray, patches: list[int], *, rows: int, cols: int, primary: int | None,
             name: str) -> None:
        """Redraw the preview (and the plane, in pick mode). ``image`` is a display copy from ``denormalise``."""
        shown = annotate(np.asarray(image), patches, rows=rows, cols=cols, primary=primary, scale=3)
        self._last = (shown, rows, cols)
        if self._image_handle is None:
            self._image_handle = self.add_image(shown, label=name)
        else:
            self._image_handle.image = shown
            self._image_handle.label = name
        if self._plane_handle is not None:
            self._redraw_plane(shown)

    def set_pick_mode(self, active: bool, *, pose: tuple | None = None) -> None:
        """``pose`` is ``(position, right, down, size)`` from ``MujocoViewport.patch_plane_pose``."""
        if not active:
            if self._plane_handle is not None:
                self._plane_handle.remove()
                self._plane_handle = None
            self._plane_pose = None
            return
        if self._last is None:
            return
        self._plane_pose = pose
        self._redraw_plane(self._last[0])

    def _redraw_plane(self, shown: np.ndarray) -> None:
        position, right, down, size = self._plane_pose
        if self._plane_handle is not None:
            self._plane_handle.remove()
        self._plane_handle = self._scene.add_image(f"/patch_picker/cam{self.camera_index}", shown, size, size,
                                                   position=tuple(position), wxyz=plane_wxyz(right, down))
        rows, cols = self._last[1], self._last[2]

        @self._plane_handle.on_click
        def _(event) -> None:
            hit = plane_hit_uv(event.ray_origin, event.ray_direction, position=position, right=right, down=down,
                               render_width=size, render_height=size)
            if hit is None:
                return
            u, v = hit
            row, col, _ = patch_at(int(u * PATCH_VIEW), int(v * PATCH_VIEW), rows=rows, cols=cols)
            # The plane shows the display image, so the hit column is mirrored back into tensor order.
            self.on_pick(self.camera_index, patch_from_display(row, col, cols=cols))

    def clear(self) -> None:
        if self._image_handle is not None:
            self._image_handle.remove()
            self._image_handle = None
        self.set_pick_mode(False)
        self._last = None


class PatchMask:
    """The Patch mask tab: selected patches across the policy cameras, their previews, and pick mode.

    ``observe()`` returns the current policy observation (or None before the policy is loaded); ``on_change()`` runs
    after every change of the selection.
    """

    def __init__(self, gui, tab, *, viewport, status, observe: Callable[[], object],
                 on_change: Callable[[], None]) -> None:
        self._gui, self._viewport, self._status = gui, viewport, status
        self._observe, self._on_change = observe, on_change
        #: (camera, patch) in tensor order; the last one is drawn as the primary.
        self.selections: list[tuple[int, int]] = []
        self.rows = self.cols = 16
        self._images: dict[int, np.ndarray] = {}
        self._names: dict[int, str] = {}
        self._pickers: dict[int, PatchGridPicker] = {}
        self._picking = False
        with tab:
            gui.add_html(theme.heading("patch mask"))
            self._text = HtmlText(gui, tab, theme.note("no patch mask"), order=0.5)
            self.refresh_btn = gui.add_button("Refresh current inputs", icon="refresh")
            self.clear_btn = gui.add_button(
                "Clear patch mask", hint="With a mask, every image effect is confined to those raw camera pixels.")
            self.pick_btn = gui.add_button(
                "Pick in 3D view", icon="pointer",
                hint="Panel images report no clicks; this puts the same images on clickable planes in the 3D view.")
            self._container = gui.add_folder(None, expand_by_default=True)

    @property
    def buttons(self) -> list:
        return [self.refresh_btn, self.clear_btn, self.pick_btn]

    def refresh(self) -> None:
        o = self._observe()
        if o is not None:
            self.show(o)

    def show(self, o) -> None:
        """Keep the grids in sync with the policy inputs of observation o."""
        images, names = policy_views(o)
        self._images = dict(zip(o.cameras, images, strict=True))
        self._names = dict(zip(o.cameras, names, strict=True))
        h, w = o.images[0].shape[-2:]
        self.rows, self.cols = grid_geometry((h // 14) * (w // 14))
        self.selections = [(camera, patch) for camera, patch in self.selections
                           if camera in self._images and patch < self.rows * self.cols]
        if set(self._pickers) != set(self._images):
            self._exit_pick_mode()
            for picker in self._pickers.values():
                picker.clear()
            self._pickers = {i: PatchGridPicker(self._gui, self._container, camera_index=i, on_pick=self._on_pick,
                                                scene=self._viewport.server.scene) for i in self._images}
        primary = self.selections[-1] if self.selections else None
        for i, picker in self._pickers.items():
            selected = [patch for camera, patch in self.selections if camera == i]
            primary_index = selected.index(primary[1]) if primary is not None and primary[0] == i else None
            picker.show(self._images[i], selected, rows=self.rows, cols=self.cols, primary=primary_index,
                        name=self._names[i])
        self._show_text()

    def _show_text(self) -> None:
        if not self.selections:
            self._text.set(theme.note("no patch mask — image effects apply to the whole image"))
            return
        labels = [f"{('agent', 'wrist')[camera]}[{patch // self.cols},{patch % self.cols}]"
                  for camera, patch in self.selections]
        self._text.set(theme.note(f"patch mask ({len(labels)}): " + ", ".join(labels)))

    def regions(self, raw_h: int, raw_w: int) -> dict[str, tuple[tuple[int, int, int, int], ...]]:
        """Selected patches as raw-image rectangles per camera key (the effects run on the raw images)."""
        regions: dict[str, list] = {}
        for camera, patch in self.selections:
            bbox = patch_bbox_in_raw_image(patch, rows=self.rows, cols=self.cols, raw_h=raw_h, raw_w=raw_w)
            regions.setdefault(IMAGE_KEYS[camera], []).append(bbox)
        return {key: tuple(value) for key, value in regions.items()}

    def clear(self) -> None:
        if self.selections:
            self.selections.clear()
            self._on_change()

    def _on_pick(self, camera: int, patch: int) -> None:
        if (camera, patch) in self.selections:
            self.selections.remove((camera, patch))
        else:
            self.selections.append((camera, patch))
        self._on_change()

    def toggle_pick_mode(self) -> None:
        if self._picking:
            self._exit_pick_mode()
            return
        if not self._pickers:
            self.refresh()
        if not self._pickers:
            self._status.set("no camera planes yet -- press Refresh current inputs first", "danger")
            return
        self._picking = True
        self.pick_btn.label = "Back to 3D view"
        self._viewport.set_content_visible(False)
        live = sorted(self._pickers)
        for order, i in enumerate(live):
            self._pickers[i].set_pick_mode(True, pose=self._viewport.patch_plane_pose(order, len(live)))
        self._status.set("click patches to add or remove them from the mask", "accent")

    def _exit_pick_mode(self) -> None:
        if not self._picking:
            return
        self._picking = False
        self.pick_btn.label = "Pick in 3D view"
        self._viewport.set_content_visible(True)
        for picker in self._pickers.values():
            picker.set_pick_mode(False)
