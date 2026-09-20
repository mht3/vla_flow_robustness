"""Size of the context change Delta c = VLM(o') - VLM(o), on the valid prefix tokens of batch row 0."""

import torch


def layers(c):
    """The frame context as a list of (K_l, V_l) matrices [valid tokens, kv heads * head_dim] of batch row 0, as
    float64 CPU copies (K after RoPE, as the action expert attends to it)."""
    keep = c.pad[0].bool()
    return [tuple(t[0][:, keep].transpose(0, 1).flatten(1).cpu().double() for t in (k, v)) for k, v, *_ in c.kv]


@torch.no_grad()
def context_change(kv, kv_prime):
    """||Delta c|| between two layers() lists:
    fro      the l2 norm of the vectorized change, the norm of the paper's vectorized analysis;
    fro_rel  fro / ||c||_F;
    op       max_l max(||Delta K_l||_2, ||Delta V_l||_2), the spectral norm of block-diag(Delta K_1, Delta V_1, ...)."""
    fro2, c2, op = 0.0, 0.0, 0.0
    for pair, pair_prime in zip(kv, kv_prime, strict=True):
        for a, b in zip(pair, pair_prime, strict=True):
            d = b - a
            fro2 += float((d ** 2).sum())
            c2 += float((a ** 2).sum())
            op = max(op, float(torch.linalg.matrix_norm(d, ord=2)))
    return {"fro": fro2 ** 0.5, "fro_rel": (fro2 / c2) ** 0.5, "op": op}
