"""Drawing the selected patches onto a camera image, in red."""

from __future__ import annotations

import numpy as np

from .patch_geometry import mirror_col


def annotate(image: np.ndarray, patches: list[int], *, rows: int, cols: int, primary: int | None = None,
             scale: int = 3) -> np.ndarray:
    """Box ``patches`` (tensor-order indices) on a display copy of a camera image, magnified ``scale`` times.

    The display copy is un-mirrored by ``feeds.denormalise`` while the indices are in tensor column order, so the
    column is mirrored here; boxing it directly would mark the mirrored patch.
    """
    out = np.repeat(np.repeat(np.asarray(image), scale, axis=0), scale, axis=1)
    h, w = out.shape[:2]
    ph, pw = h / rows, w / cols
    for order, patch in enumerate(patches):
        row, col = divmod(int(patch), cols)
        col = mirror_col(col, cols)
        y0, y1 = int(row * ph), int((row + 1) * ph) - 1
        x0, x1 = int(col * pw), int((col + 1) * pw) - 1
        colour = (235, 40, 40) if order == primary else (235, 120, 110)
        for t in range(2 if order == primary else 1):
            out[max(y0 + t, 0), x0:x1 + 1] = colour
            out[min(y1 - t, h - 1), x0:x1 + 1] = colour
            out[y0:y1 + 1, max(x0 + t, 0)] = colour
            out[y0:y1 + 1, min(x1 - t, w - 1)] = colour
    return out
