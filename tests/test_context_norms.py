"""The context-change norms on a synthetic cache: padding is ignored, Frobenius is the l2 norm of the vectorized
change, and the operator norm is the largest per-layer spectral norm over [tokens, heads * head_dim]."""

from types import SimpleNamespace

import torch

from vla_flow_robustness.frame_analysis.context import context_change, layers

B, HEADS, SEQ, VALID, DIM, L = 2, 2, 7, 5, 4, 3


def cache(kv, pad):
    return SimpleNamespace(kv=[(k, v, None) for k, v in kv], pad=pad)


def test_norms_of_a_known_change():
    gen = torch.Generator().manual_seed(0)

    def randn(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.float64)

    pad = torch.tensor([[1] * VALID + [0] * (SEQ - VALID)] * B, dtype=torch.bool)
    kv = [(randn(B, HEADS, SEQ, DIM), randn(B, HEADS, SEQ, DIM)) for _ in range(L)]
    delta = [[torch.zeros(B, HEADS, SEQ, DIM, dtype=torch.float64) for _ in range(2)] for _ in range(L)]
    u, w = randn(VALID), randn(HEADS, DIM)
    delta[1][1][:, :, :VALID] = torch.einsum("t,hd->htd", u, w)       # rank one across both heads of V_2
    spread = torch.eye(VALID, HEADS * DIM, dtype=torch.float64) * 0.6 * float(u.norm() * w.norm())
    delta[2][0][:, :, :VALID] = spread.reshape(VALID, HEADS, DIM).transpose(0, 1)   # K_3: larger fro, smaller op
    delta[2][0][:, :, VALID:] = 1e3                                                  # padded tokens are not part of c
    kv_prime = [tuple(t + d for t, d in zip(p, dp, strict=True)) for p, dp in zip(kv, delta, strict=True)]

    got = context_change(layers(cache(kv, pad)), layers(cache(kv_prime, pad)))

    size = float(u.norm() * w.norm())
    fro = (size ** 2 + VALID * (0.6 * size) ** 2) ** 0.5
    c_fro = sum(float((t[0, :, :VALID] ** 2).sum()) for p in kv for t in p) ** 0.5
    assert abs(got["fro"] - fro) < 1e-9 * fro
    assert abs(got["op"] - size) < 1e-9 * size
    assert abs(got["fro_rel"] - fro / c_fro) < 1e-12
