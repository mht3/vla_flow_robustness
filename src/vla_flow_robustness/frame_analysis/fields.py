"""The velocity field at fixed flow states, e.g. a grid on the clean cloud's principal plane."""

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..robustness_bound.transport import ACTION_DIM
from .clouds import chunks


@torch.no_grad()
def field_at(policy, o, points, batch, steps=None):
    """The checkpoint's v at each step k in `steps` (default all N) at every point [n, chunk * 7].

    Returns [len(steps), n, chunk * 7] float32; the padded action dimensions of the states are zero.
    """
    steps = range(policy.N) if steps is None else steps
    n, chunk = len(points), policy.config.chunk_size
    grid = torch.zeros(n, chunk, policy.config.max_action_dim, device=policy.device)
    grid[..., :ACTION_DIM] = torch.as_tensor(points.reshape(n, chunk, ACTION_DIM), dtype=torch.float32)
    out = []
    with sdpa_kernel(SDPBackend.MATH):
        c = policy.context(o.replicate(batch))
        for g, m in chunks(grid, batch):
            v = torch.stack([policy.velocity(c, g, k) for k in steps])
            out.append(v[:, :m, :, :ACTION_DIM].float().cpu())
    return torch.cat(out, 1).reshape(len(steps), n, -1).numpy()
