"""The policy's camera tensors, made displayable.

The panels show the tensors the policy consumed, after the image effects and preprocessing, not a render of the scene.
One thing is deliberately not shown as the policy sees it: lerobot's ``LiberoProcessorStep`` flips both image axes of
robosuite's bottom-up buffer, so the policy eats a left-right mirror of the scene (the ``HuggingFaceVLA/libero``
convention it was trained on). :func:`denormalise` flips it back so the panels agree with the 3D viewport; pixel values
are untouched, and patch indices stay in the tensor's own column order (see ``patch_geometry``).
"""

from __future__ import annotations

import numpy as np

CAMERA_LABELS = ("Agent view", "Wrist view")


def denormalise(image) -> np.ndarray:
    """A SigLIP ``[3, H, W]`` tensor or array in ``[-1, 1]`` -> an un-mirrored ``[H, W, 3]`` uint8 copy."""
    array = np.asarray(image.detach().float().cpu() if hasattr(image, "detach") else image)
    array = np.transpose(array, (1, 2, 0))
    return np.ascontiguousarray(np.clip((array + 1.0) * 127.5, 0, 255).astype(np.uint8)[:, ::-1])


def policy_views(o) -> tuple[list[np.ndarray], list[str]]:
    """Display copies of the real cameras of an observation o, with their labels (the third slot is an empty pad)."""
    # Copies, never views: viser may encode after this returns, and a later preprocessing pass can reuse the buffer.
    return [denormalise(o.images[i][0]) for i in o.cameras], [CAMERA_LABELS[n] for n in range(len(o.cameras))]
