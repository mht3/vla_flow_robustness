"""Pure geometry: SigLIP patch indices to pixel and world coordinates.

Patch indices and their ``(row, col)`` are always in the tensor's own order. Two images differ from it: the display
copy (``feeds.denormalise`` un-mirrors columns; convert with :func:`mirror_col`) and the raw camera render (both axes
flipped; see :func:`patch_bbox_in_raw_image`). Getting either wrong marks or perturbs the mirrored patch, which still
looks plausible.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

#: Pixel size a click on a patch plane in the 3D view is mapped into before :func:`patch_at`.
PATCH_VIEW = 448


def grid_geometry(n_tokens: int) -> tuple[int, int]:
    """``(rows, cols)`` for a square patch grid of ``n_tokens``."""
    side = int(round(n_tokens**0.5))
    if side * side != n_tokens:
        raise ValueError(f"{n_tokens} patch tokens is not a square grid")
    return side, side


def patch_at(x: int, y: int, *, rows: int, cols: int, size: int = PATCH_VIEW):
    """Click coordinates -> ``(row, col, index)`` within a camera's patch grid."""
    col = min(max(int(x * cols / size), 0), cols - 1)
    row = min(max(int(y * rows / size), 0), rows - 1)
    return row, col, row * cols + col


def mirror_col(col: int, cols: int) -> int:
    """Tensor column <-> display column (its own inverse)."""
    return cols - 1 - int(col)


def patch_from_display(row: int, col: int, *, cols: int) -> int:
    """``(row, display col)`` -> the tensor-order patch index it names."""
    return int(row) * cols + mirror_col(col, cols)


def plane_axes(bearing: np.ndarray, *, world_up=(0.0, 0.0, 1.0)) -> tuple[np.ndarray, np.ndarray]:
    """``(right, down)``: an orthonormal basis for a picker plane facing ``bearing``, as image column and row axes
    (``down`` is ``-world_up`` so the image stays upright)."""
    up = np.asarray(world_up, dtype=float)
    bearing = np.asarray(bearing, dtype=float)
    bearing = bearing / np.linalg.norm(bearing)
    right = np.cross(up, bearing)
    norm = np.linalg.norm(right)
    if norm < 1e-9:
        raise ValueError("bearing is parallel to world_up; cannot orient the plane")
    return right / norm, -up


def plane_wxyz(right, down) -> tuple[float, float, float, float]:
    """The scene-node rotation whose local +X / +Y axes point along ``right`` / ``down``, as ``plane_hit_uv``
    assumes (viser's default rotation would lay the plane flat on the floor)."""
    right = np.asarray(right, dtype=float)
    down = np.asarray(down, dtype=float)
    rotation = np.stack([right, down, np.cross(right, down)], axis=1)  # columns = local axes in world coords
    x, y, z, w = Rotation.from_matrix(rotation).as_quat()
    return float(w), float(x), float(y), float(z)


def plane_hit_uv(ray_origin, ray_direction, *, position, right, down,
                  render_width: float, render_height: float):
    """A world-space click ray -> image coordinates ``(u, v)`` (``(0, 0)`` top-left) on a plane, or ``None``.

    ``position`` is the plane's centre and ``right`` / ``down`` its axes from :func:`plane_axes`.

    viser draws a ``render_width`` x ``render_height`` plane flipped 180 degrees about its local X axis with a
    flipY-textured image, and the two flips cancel for ``v``. Returns ``None`` for a ray parallel to the plane, one
    hitting it behind its origin, or a hit outside the rectangle.
    """
    ro = np.asarray(ray_origin, dtype=float)
    rd = np.asarray(ray_direction, dtype=float)
    pos = np.asarray(position, dtype=float)
    right = np.asarray(right, dtype=float)
    down = np.asarray(down, dtype=float)
    normal = np.cross(right, down)
    denom = float(np.dot(rd, normal))
    if abs(denom) < 1e-9:
        return None
    t = float(np.dot(pos - ro, normal) / denom)
    if t < 0:
        return None
    offset = (ro + t * rd) - pos
    u = float(np.dot(offset, right)) / render_width + 0.5
    v = float(np.dot(offset, down)) / render_height + 0.5
    eps = 1e-9
    if not (-eps <= u <= 1.0 + eps and -eps <= v <= 1.0 + eps):
        return None
    return min(max(u, 0.0), 1.0), min(max(v, 0.0), 1.0)


def patch_bbox_in_raw_image(patch_index: int, *, rows: int, cols: int, raw_h: int,
                            raw_w: int) -> tuple[int, int, int, int]:
    """Tensor-order patch index -> pixel bbox ``(y0, y1, x0, x1)`` in the raw (pre-rotation) camera render.

    lerobot's ``LiberoProcessorStep`` flips both image axes of the raw render to make the tensor, and image effects
    corrupt the raw render, so the bbox is point-reflected; otherwise the effect would land on the reflected patch.
    """
    row, col = divmod(int(patch_index), cols)
    y0, y1 = round(row * raw_h / rows), round((row + 1) * raw_h / rows)
    x0, x1 = round(col * raw_w / cols), round((col + 1) * raw_w / cols)
    return raw_h - y1, raw_h - y0, raw_w - x1, raw_w - x0
