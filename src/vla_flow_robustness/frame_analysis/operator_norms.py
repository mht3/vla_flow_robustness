"""The operator norms of the clean flow that the a-priori Wasserstein-2 bound (the paper's Theorem 1, eq. 47)
multiplies its curvature constants by. Everything here is evaluated on the clean trajectory.

    a_k   = ||J^z_k||_2                          propagates the envelope r_k of ||delta_k||
    b_k   = ||J^c_k||_2                          carries the backbone's curvature into r_k
    tau_l = ||S T_{N,l+1}||_2                    carries the one-step residual e_l to the executed chunk
    sigma = ||sum_l S T_{N,l+1} J^c_l||_2        carries e_c = Delta c - Delta c-hat to the executed chunk

per draw, by power iteration on A^T A with the products applied by torch.func.jvp and their transposes by
torch.func.vjp, so no Jacobian is formed. The batch rows of the policy are independent, so one call iterates every
draw of a batch at once, each row normalised on its own.

TODO(theory): power iteration approaches a norm from below, so these are estimates, not the upper bounds a
certificate needs; `iters` trades that gap against cost.
"""

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..robustness_bound.transport import ACTION_DIM, N_EXEC


def select(x):
    """S: the executed coordinates of a state [B, chunk, 32], zero elsewhere (S^T S as a projector on the state)."""
    out = torch.zeros_like(x)
    out[:, :N_EXEC, :ACTION_DIM] = x[:, :N_EXEC, :ACTION_DIM]
    return out


def row_norm(xs):
    """Per batch row, the l2 norm over every tensor of a tuple."""
    return torch.sqrt(sum((x.flatten(1).double() ** 2).sum(1) for x in xs)).float()


def scale(xs, s):
    return tuple(x * s.view(-1, *[1] * (x.dim() - 1)) for x in xs)


class CleanFlow:
    """J^z_k, J^c_k and their transposes at the clean states z [N+1, B, chunk, 32] of one batch."""

    def __init__(self, policy, c, z):
        self.policy, self.c, self.z, self.dt = policy, c, z, policy.dt

    def jvp(self, k, dz, dc=None):
        """J^z_k dz + J^c_k dc."""
        return dz + self.dt * self.policy.velocity_jvp(self.c, self.z[k], dz, k, dc)[1]

    def context_jvp(self, k, dc):
        return self.dt * self.policy.velocity_jvp(self.c, self.z[k], torch.zeros_like(self.z[k]), k, dc)[1]

    def vjp(self, k, y):
        """(J^z_k)^T y and (J^c_k)^T y."""
        def v(tensors, q):
            return self.policy.velocity(self.c.with_tensors(tensors), q, k)

        with torch.enable_grad():
            gc, gz = torch.func.vjp(v, self.c.tensors, self.z[k])[1](y)
        return y + self.dt * gz, scale(gc, torch.full((y.shape[0],), self.dt, device=y.device))


def power(apply, transpose, x, iters):
    """||A||_2 per batch row: x <- A^T A x, normalised per row; x is a tuple of tensors."""
    norm = None
    for _ in range(iters):
        x = scale(x, 1.0 / row_norm(x).clamp_min(1e-30))
        y = apply(x)
        norm = row_norm(y if isinstance(y, tuple) else (y,))
        x = transpose(y)
    return norm


@torch.no_grad()
def clean_norms(policy, c, z, iters=10, seed=0):
    """{"a": [N, B], "b": [N, B], "tau": [N, B], "sigma": [B]} for the clean states z [N+1, B, chunk, 32]."""
    flow, N = CleanFlow(policy, c, z), policy.N
    gen = torch.Generator(device=z.device).manual_seed(seed)

    def noise_like(x):
        return torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=gen)

    dz0, dc0 = (noise_like(z[0]),), tuple(noise_like(t) for t in c.tensors)
    out = {"a": [], "b": [], "tau": []}
    with sdpa_kernel(SDPBackend.MATH):
        for k in range(N):
            out["a"].append(power(lambda x, k=k: flow.jvp(k, x[0]), lambda y, k=k: (flow.vjp(k, y)[0],), dz0, iters))
            out["b"].append(power(lambda x, k=k: flow.context_jvp(k, x), lambda y, k=k: flow.vjp(k, y)[1], dc0, iters))
        for l in range(N):                                   # S T_{N,l+1}: steps l+1 .. N-1, then S

            def forward(x, l=l):
                d = x[0]
                for k in range(l + 1, N):
                    d = flow.jvp(k, d)
                return select(d)

            def backward(y, l=l):
                lam = select(y)
                for k in range(N - 1, l, -1):
                    lam = flow.vjp(k, lam)[0]
                return (lam,)

            out["tau"].append(power(forward, backward, dz0, iters) if l < N - 1
                              else torch.ones(z.shape[1], device=z.device))          # T_{N,N} = I and ||S||_2 = 1

        def response(dc):
            d = torch.zeros_like(z[0])
            for k in range(N):
                d = flow.jvp(k, d, dc)
            return select(d)

        def response_t(y):
            lam, acc = select(y), None
            for k in range(N - 1, -1, -1):
                lam_next, gc = flow.vjp(k, lam)
                acc = gc if acc is None else tuple(a + g for a, g in zip(acc, gc, strict=True))
                lam = lam_next
            return acc

        sigma = power(response, response_t, dc0, iters)
    return {**{key: torch.stack(v).cpu().numpy() for key, v in out.items()}, "sigma": sigma.cpu().numpy()}


@torch.no_grad()
def step_norms(policy, c, z, iters=10, seed=0):
    """The theorem at every flow step k = 1..N instead of the endpoint alone, with S the executed coordinates of z_k:
    {"tau": [N, N, B], "sigma": [N, B]} with tau[k - 1, l] = ||S T_{k,l+1}||_2 for l < k (0 for l >= k) and
    sigma[k - 1] = ||sum_{l<k} S T_{k,l+1} J^c_l||_2. Row k = N is clean_norms' tau and sigma: the same seeded start
    vectors make it the same numbers."""
    flow, N, B = CleanFlow(policy, c, z), policy.N, z.shape[1]
    gen = torch.Generator(device=z.device).manual_seed(seed)

    def noise_like(x):
        return torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=gen)

    dz0, dc0 = (noise_like(z[0]),), tuple(noise_like(t) for t in c.tensors)
    tau = torch.zeros(N, N, B, device=z.device)
    sigma = []
    with sdpa_kernel(SDPBackend.MATH):
        for k in range(1, N + 1):
            for l in range(k):                               # S T_{k,l+1}: steps l+1 .. k-1, then S
                if l == k - 1:
                    tau[k - 1, l] = 1.0                      # T_{k,k} = I and ||S||_2 = 1
                    continue

                def forward(x, k=k, l=l):
                    d = x[0]
                    for j in range(l + 1, k):
                        d = flow.jvp(j, d)
                    return select(d)

                def backward(y, k=k, l=l):
                    lam = select(y)
                    for j in range(k - 1, l, -1):
                        lam = flow.vjp(j, lam)[0]
                    return (lam,)

                tau[k - 1, l] = power(forward, backward, dz0, iters)

            def response(dc, k=k):
                d = torch.zeros_like(z[0])
                for j in range(k):
                    d = flow.jvp(j, d, dc)
                return select(d)

            def response_t(y, k=k):
                lam, acc = select(y), None
                for j in range(k - 1, -1, -1):
                    lam_next, gc = flow.vjp(j, lam)
                    acc = gc if acc is None else tuple(a + g for a, g in zip(acc, gc, strict=True))
                    lam = lam_next
                return acc

            sigma.append(power(response, response_t, dc0, iters))
    return {"tau": tau.cpu().numpy(), "sigma": torch.stack(sigma).cpu().numpy()}


@torch.no_grad()
def exact_norms(policy, c_rows, z):
    """tau and sigma of clean_norms exactly, not by power iteration (which approaches a norm from below): both maps end
    in S, 70 rows, so their largest singular value is the square root of the largest eigenvalue of the 70 x 70 Gram
    matrix G G^T, whose rows G^T e_i one reverse sweep gives for all 70 unit vectors at once (the batch holds them).
    `c_rows`: the frame context at batch 70 (frame_context(policy, o, 70)); z [N+1, draws, chunk, 32]. Returns
    {"tau": [N, draws], "sigma": [draws]} and, per flow step k = 1..N with S on the executed z_k, "tau_steps"
    [N, N, draws] and "sigma_steps" [N, draws] as operator_norms.step_norms lays them out."""
    N, draws, rows = policy.N, z.shape[1], N_EXEC * ACTION_DIM
    unit = torch.zeros(rows, *z.shape[2:], device=z.device, dtype=z.dtype)
    idx = torch.arange(rows, device=z.device)
    unit[idx, idx // ACTION_DIM, idx % ACTION_DIM] = 1.0            # S^T e_i, one executed coordinate per row
    tau_steps = torch.zeros(N, N, draws, device=z.device)
    sigma_steps = torch.zeros(N, draws, device=z.device)

    def top(g):                                                   # ||G||_2 from the rows of G^T: sqrt(lambda_max(G G^T))
        f = g.flatten(1)
        return torch.linalg.eigvalsh((f @ f.T).double())[-1].clamp_min(0).sqrt().float()

    with sdpa_kernel(SDPBackend.MATH):
        for d in range(draws):
            flow = CleanFlow(policy, c_rows, z[:, d:d + 1].expand(-1, rows, -1, -1).contiguous())
            for k in range(1, N + 1):                             # S on z_k: sweep back from step k - 1
                lam, acc = unit.clone(), None
                for j in range(k - 1, -1, -1):
                    tau_steps[k - 1, j, d] = top(lam)             # lam = T_{k,j+1}^T S^T e_i
                    lam, gc = flow.vjp(j, lam)
                    flat = torch.cat([t.flatten(1) for t in gc], 1)
                    acc = flat if acc is None else acc.add_(flat)
                sigma_steps[k - 1, d] = top(acc)
    return {"tau": tau_steps[-1].cpu().numpy(), "sigma": sigma_steps[-1].cpu().numpy(),
            "tau_steps": tau_steps.cpu().numpy(), "sigma_steps": sigma_steps.cpu().numpy()}
