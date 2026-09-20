"""The MuJoCo scene in the browser (mjviser), with a drag gizmo on the movable objects.

Geometry is uploaded once; after that only body poses cross the wire, and rendering happens in the client's WebGL, so
the viewport does not compete with the policy for the GPU. MuJoCo's free-joint ``qpos`` ``[x, y, z, qw, qx, qy, qz]``
and viser's transform control ``(position, wxyz)`` share order and world frame; the one wrinkle is that a body's
rendered origin (``data.xpos``) and its joint coordinate (``qpos[:3]``) can differ by a fixed offset, which is measured
once per attach and carried.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

import mujoco
import numpy as np
from mjviser.scene import ViserMujocoScene

from ...sim.handles import ROBOT_PREFIXES
from .ground import draw_textured_planes
from .patch_geometry import plane_axes


class MujocoViewport:
    #: Roughly LIBERO's agentview bearing (front, slightly right, above), so the first view resembles the policy's.
    VIEW_BEARING = np.array([1.0, -0.75, 0.55])

    def __init__(self, server, session, *, on_pose_change: Callable[[str], None] | None = None):
        self.server = server
        self.session = session
        self.on_pose_change = on_pose_change
        self._scene = ViserMujocoScene(server, session.handles.model, num_envs=1)
        # Two overlapping rebuilds create viser nodes with identical names, and viser marks the first build's handles
        # removed under it.
        self._rebuild_lock = threading.RLock()
        self._gizmo = None
        self._gizmo_for: str | None = None
        self._offset = np.zeros(3)
        self._suspend = False
        self._light_labels: dict[str, object] = {}
        self._ground: list = []
        self._hidden_geom_groups: list | None = None
        self._hidden_site_groups: list | None = None
        self._apply_view_defaults()
        self.sync()
        self._frame_scale = self._scene_scale()

    def _apply_view_defaults(self) -> None:
        """Hide collision hulls, site markers and the world triad; draw the real floor.

        On every (re)build: a fresh ``ViserMujocoScene`` comes back with mjviser's own defaults.
        """
        geoms = list(self._scene.geom_groups_visible)
        geoms[0] = False  # group 0 is the collision hull, group 1 the visual mesh; mjviser draws both
        self._set_groups(geoms=geoms, sites=[False] * 6)
        self.server.scene.world_axes.visible = False
        self._draw_ground()

    def _draw_ground(self) -> None:
        for handle in self._ground:
            _safely(handle.remove)
        handles = self.session.handles
        try:
            self._ground = draw_textured_planes(self.server, handles.model, handles.data)
        except Exception:  # noqa: BLE001 - cosmetic: mjviser's grid is a worse picture, not a broken app
            self._ground = []

    def sync(self) -> None:
        """Push the simulator's current state to every connected client."""
        scene = self._scene
        if scene is not None:  # None mid-rebuild; the next sync gets the new scene
            scene.update_from_mjdata(self.session.handles.data)

    def rebuild(self, session) -> None:
        """Swap in another task's scene.

        The old scene is disposed before the new one is built. viser removes by node name and cascades to children,
        and tasks share most names but not all shapes (``libero_90`` splits ``/fixed_bodies/world/group1`` into
        ``sub0..sub4``), so building first registered the new sub-meshes under the old live node and disposing then
        removed them from under the new scene.
        """
        with self._rebuild_lock:
            self.clear_gizmo()
            for handle in [*self._light_labels.values(), *self._ground]:
                _safely(handle.remove)
            self._light_labels.clear()
            self._ground = []
            self.session = session
            old_scene, self._scene = self._scene, None
            _dispose_scene(old_scene)
            self._scene = ViserMujocoScene(self.server, session.handles.model, num_envs=1)
            self._hidden_geom_groups = None
            self._hidden_site_groups = None
            self._apply_view_defaults()
            self.sync()
            self._frame_scale = self._scene_scale()

    def _set_groups(self, geoms=None, sites=None) -> None:
        scene = self._scene
        if scene is None:  # mid-rebuild; _apply_view_defaults re-applies this
            return

        def mutate() -> None:
            if geoms is not None:
                scene.geom_groups_visible[:] = geoms
            if sites is not None:
                scene.site_groups_visible[:] = sites
            scene._sync_visibilities()

        scene._apply_visualization_change(mutate)

    def set_content_visible(self, visible: bool) -> None:
        """Hide (or restore) the robot scene while the patch planes are up; restores the groups as they were."""
        scene = self._scene
        if scene is None:
            return
        if visible:
            geoms = self._hidden_geom_groups if self._hidden_geom_groups is not None else [True] * 6
            sites = (self._hidden_site_groups if self._hidden_site_groups is not None
                     else [True, True, True, False, False, False])
            self._hidden_geom_groups = self._hidden_site_groups = None
        else:
            self._hidden_geom_groups = list(scene.geom_groups_visible)
            self._hidden_site_groups = list(scene.site_groups_visible)
            geoms, sites = [False] * 6, [False] * 6
        self._set_groups(geoms, sites)
        for handle in self._ground:  # the floor is ours, not one of mjviser's groups
            handle.visible = visible

    def _scene_scale(self) -> float:
        extent = float(getattr(self.session.handles.model.stat, "extent", 1.0) or 1.0)
        return max(0.05, min(0.25, extent * 0.12))

    # -- drag gizmo -------------------------------------------------------- #

    def clear_gizmo(self) -> None:
        if self._gizmo is not None:
            _safely(self._gizmo.remove)
        self._gizmo = None
        self._gizmo_for = None

    def attach_gizmo(self, label: str | None) -> None:
        """Put a drag handle on ``label``'s object, or remove it when None."""
        self.clear_gizmo()
        if not label:
            return
        scene = self.session.scene
        obj = scene.resolve(label)
        if obj is None:
            return
        data = self.session.handles.data
        pose = obj.pose(data)
        self._offset = np.asarray(data.xpos[obj.body_id], dtype=float) - pose[:3]
        control = self.server.scene.add_transform_controls(
            f"/drag/{obj.name}", scale=self._frame_scale, position=tuple(pose[:3] + self._offset),
            wxyz=tuple(pose[3:7]), line_width=3.0, depth_test=False)
        self._gizmo = control
        self._gizmo_for = obj.name

        @control.on_update
        def _(_) -> None:
            # Fires continuously while dragging: write qpos, forward, push poses. viser runs these on a thread pool,
            # and scene.apply() restores the model before replaying edits, hence the session lock.
            if self._suspend:
                return
            with self.session.lock:
                position = np.asarray(control.position, dtype=float) - self._offset
                scene.set_pose(obj.name, [*position, *np.asarray(control.wxyz, dtype=float)])
                scene.apply()
                self.sync()

        @control.on_drag_end
        def _(_) -> None:
            # Re-reading the observation means a camera render: once per drag, not per update.
            if not self._suspend and self.on_pose_change:
                self.on_pose_change(obj.label)

    def refresh_gizmo(self) -> None:
        """Move the handle to wherever the object now is, without firing its callbacks.

        A scene rebuild leaves the handle alive in Python and gone in the browser (assigning then raises), so a stale
        handle is re-attached instead of written to.
        """
        if self._gizmo is None or self._gizmo_for is None:
            return
        obj = self.session.scene.resolve(self._gizmo_for)
        if obj is None:
            self.clear_gizmo()
            return
        pose = obj.pose(self.session.handles.data)
        self._suspend = True
        try:
            self._gizmo.position = tuple(pose[:3] + self._offset)
            self._gizmo.wxyz = tuple(pose[3:7])
        except RuntimeError:
            self._gizmo = None
            self._gizmo_for = None
            self._suspend = False
            self.attach_gizmo(obj.label)
        finally:
            self._suspend = False

    # -- camera ------------------------------------------------------------ #

    def frame_scene(self, client) -> None:
        """Point a client at the objects; mjviser's default puts a LIBERO tabletop a few pixels across."""
        centre, distance = self._workspace()
        bearing = self.VIEW_BEARING / np.linalg.norm(self.VIEW_BEARING)
        client.camera.up_direction = (0.0, 0.0, 1.0)
        client.camera.position = tuple(centre + bearing * distance)
        client.camera.look_at = tuple(centre)

    def patch_plane_pose(self, index: int, count: int, *, size: float = 0.32,
                         gap: float = 0.06) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """``(position, right, down, size)`` of clickable patch plane ``index`` of ``count``, side by side, facing
        the default view in front of the workspace."""
        centre, distance = self._workspace()
        bearing = self.VIEW_BEARING / np.linalg.norm(self.VIEW_BEARING)
        right, down = plane_axes(bearing)
        origin = centre + bearing * distance * 0.35
        span = (count - 1) * (size + gap)
        return origin + right * (index * (size + gap) - span / 2), right, down, size

    def _workspace(self) -> tuple[np.ndarray, float]:
        """Centre and viewing distance of every visible non-robot body.

        Not only free-floating objects: ``libero_goal``'s drawers and doors are hinged, and framing an empty set fell
        back to the whole-scene extent.
        """
        model, data = self.session.handles.model, self.session.handles.data
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(model.nbody)]
        bodies = [b for b in range(1, model.nbody)
                  if not names[b].lower().startswith(ROBOT_PREFIXES) and int(model.body_geomnum[b]) > 0]
        if not bodies:
            return np.asarray(model.stat.center, dtype=float), 2.4 * float(model.stat.extent)
        points = np.asarray(data.xpos[bodies], dtype=float)
        lo, hi = points.min(axis=0), points.max(axis=0)
        return (lo + hi) / 2.0, max(1.4, float(np.linalg.norm(hi - lo)) / 2.0 * 2.6)

    # -- lights ------------------------------------------------------------ #

    def show_light_markers(self, show: bool) -> None:
        model = self.session.handles.model
        for i, name in enumerate(self.session.scene.light_names):
            position = tuple(float(v) for v in model.light_pos[i])
            handle = self._light_labels.get(name)
            try:
                if handle is None:
                    raise RuntimeError("not created yet")
                handle.position = position
                handle.visible = show
            except RuntimeError:  # never created, or removed by a scene rebuild
                self._light_labels[name] = self.server.scene.add_label(f"/lights/{name}", f"* {name}",
                                                                       position=position, visible=show)


def _safely(fn) -> None:
    """Removing an already-removed viser node must not abort a rebuild."""
    try:
        fn()
    except RuntimeError:
        pass


def _dispose_scene(scene) -> None:
    """Remove every viser handle a discarded ``ViserMujocoScene`` created.

    mjviser has no public dispose; without this, task-specific object meshes accumulate across scene switches. The
    attribute names follow mjviser's own ``rebuild_visual_handles()``; ``getattr`` defaults make a rename fail soft.
    """
    clear_hull = getattr(scene, "_clear_hull_handles", None)
    if callable(clear_hull):
        _safely(clear_hull)
    else:
        for handle in getattr(scene, "_hull_fixed_handles", {}).values():
            _safely(handle.remove)
        for handle, _ in getattr(scene, "_hull_dynamic_handles", []):
            _safely(handle.remove)
    clear_decor = getattr(scene, "_clear_decor_handles", None)
    if callable(clear_decor):
        _safely(clear_decor)
    else:
        for handle in getattr(scene, "_decor_handles", {}).values():
            _safely(handle.remove)
    for group in getattr(scene, "_mesh_groups", []):
        _safely(group.handle.remove)
    for attr in ("_fixed_geom_handles", "_fixed_site_handles", "site_handles_by_group"):
        for handle in getattr(scene, attr, {}).values():
            _safely(handle.remove)
    frame = getattr(scene, "fixed_bodies_frame", None)
    if frame is not None:
        _safely(frame.remove)
