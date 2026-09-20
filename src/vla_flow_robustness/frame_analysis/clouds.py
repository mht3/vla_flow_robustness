"""Shared-noise action clouds: the same flow noise z_0 solved under the clean and the perturbed observation."""

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..robustness_bound.transport import ACTION_DIM


def image_change(o, o_prime):
    """||Delta o||: the change of the policy's camera inputs (preprocessed pixels in [-1, 1]), all cameras."""
    return float(torch.sqrt(sum(((o_prime.images[i][0].double() - o.images[i][0].double()) ** 2).sum()
                                for i in o.cameras)))


def image_norm(o):
    """||o||: the size of the policy's camera inputs, all cameras (the reference for a relative ||Delta o||)."""
    return float(torch.sqrt(sum((o.images[i][0].double() ** 2).sum() for i in o.cameras)))


def chunks(x, batch):
    """Rows of x in chunks of exactly `batch` (the last one zero-padded), so one context serves every chunk."""
    for s in range(0, len(x), batch):
        part = x[s:s + batch]
        pad = batch - len(part)
        yield (torch.cat([part, part.new_zeros(pad, *part.shape[1:])]) if pad else part), len(part)


@torch.no_grad()
def frame_context(policy, o, batch):
    """c = VLM(o) at `batch` identical rows, the batch size every chunk of draws is solved at."""
    with sdpa_kernel(SDPBackend.MATH):
        return policy.context(o.replicate(batch))


@torch.no_grad()
def solve(policy, o, z0, batch, c=None):
    """Final flow states z_N [n, chunk, 7] for every row of z0, float32 on the CPU. c: frame_context(o), if known."""
    c = frame_context(policy, o, batch) if c is None else c
    out = []
    with sdpa_kernel(SDPBackend.MATH):
        for z, n in chunks(z0, batch):
            out.append(policy.sample(c, z)[0][-1, :n, :, :ACTION_DIM].float().cpu())
    return torch.cat(out).numpy()
