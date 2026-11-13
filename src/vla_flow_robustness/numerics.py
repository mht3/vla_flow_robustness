"""Matrix-free derivatives and operator norms, using PyTorch autodiff."""

import torch
import torch.nn.functional as F


def row_norm(x):
    """Euclidean norm of each draw; reduce in float64 to avoid overflow."""
    return torch.linalg.vector_norm(x.flatten(1).double(), dim=1)


def unit(x):
    return F.normalize(x.flatten(1), dim=1, eps=1e-30).reshape_as(x)


@torch.no_grad()
def power_iteration(apply, transpose, initial, iterations=10):
    """Estimate ||A||_2 per independent batch row with A and A^T products.

    The estimate approaches the norm from below; it is not a certified upper bound.
    A zero operator returns zero. The caller supplies a seeded, nonzero start.
    """
    if iterations < 1:
        raise ValueError("iterations must be positive")
    x = initial
    for _ in range(iterations):
        y = apply(unit(x))
        estimate = row_norm(y)
        x = transpose(y)
    return estimate


def hessian_direction(function, primals, direction):
    """D² function(x)[v,v] by nested JVPs; no dense Hessian is formed."""
    with torch.enable_grad():
        def first(*x):
            return torch.func.jvp(function, x, direction)[1]
        return torch.func.jvp(first, primals, direction)[1]
