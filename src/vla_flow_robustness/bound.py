"""Theorem 1: first-order response plus propagated tube-curvature remainder.

Only the clean flow and measured context change enter this calculation. Finite
power iteration and curvature searches yield numerical estimates, not certificates.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .numerics import hessian_direction, power_iteration, row_norm, unit


@dataclass(frozen=True)
class Settings:
    flow_steps: int = 10
    action_steps: int = 10
    action_dim: int = 7
    first_order_draws: int = 128
    curvature_draws: int = 8
    empirical_draws: int = 512
    power_iterations: int = 10
    directions: int = 6  # two radial directions plus four fixed random directions
    interpolation_points: int = 7
    batch_size: int = 8
    noise_seed: int = 0
    direction_seed: int = 0

    @classmethod
    def preset(cls, name):
        if name == "libero_spatial":
            return cls()
        if name == "libero_object":
            return cls(directions=4, interpolation_points=5)
        if name == "droid":
            return cls(action_steps=15, action_dim=8, first_order_draws=8,
                       empirical_draws=8, power_iterations=100)
        raise ValueError(f"Unknown preset: {name}")

    def __post_init__(self):
        positive = (self.flow_steps, self.action_steps, self.action_dim, self.first_order_draws,
                    self.curvature_draws, self.empirical_draws, self.power_iterations, self.batch_size)
        if min(positive) < 1 or self.directions < 2 or self.interpolation_points < 2:
            raise ValueError("Counts must be positive; directions and interpolation points must be >= 2")
        if self.curvature_draws > self.first_order_draws:
            raise ValueError("curvature_draws must not exceed first_order_draws")
        if min(self.noise_seed, self.direction_seed) < 0:
            raise ValueError("Seeds must be nonnegative")

    def select(self, x):
        return x[..., :self.action_steps, :self.action_dim]


def rms(x):
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(np.square(x.reshape(len(x), -1)).sum(axis=1))))


class LinearizedFlow:
    """State Jacobians at a fixed clean trajectory, with products and adjoints."""

    def __init__(self, policy, context, trajectory):
        self.policy, self.context, self.trajectory = policy, context, trajectory

    def tangent(self, k, x):
        with torch.enable_grad():
            return torch.func.jvp(lambda z: self.policy.step(self.context, z, k),
                                  (self.trajectory[k],), (x,))[1]

    def adjoint(self, k, y):
        with torch.enable_grad():
            return torch.func.vjp(lambda z: self.policy.step(self.context, z, k), self.trajectory[k])[1](y)[0]


def operator_norms(flow, settings, progress=None):
    """a_k = ||J^z_k|| and tau_l = ||S J^z_(N-1) ... J^z_(l+1)||."""
    z = flow.trajectory
    gen = torch.Generator(device=z.device).manual_seed(settings.noise_seed)
    initial = torch.randn(z[0].shape, device=z.device, dtype=z.dtype, generator=gen)
    a, tau = [], []
    for k in range(flow.policy.N):
        if progress:
            progress(f"state operator norm: step {k + 1}/{flow.policy.N}")
        a.append(power_iteration(lambda x, k=k: flow.tangent(k, x),
                                 lambda y, k=k: flow.adjoint(k, y), initial, settings.power_iterations))
    for ell in range(flow.policy.N):
        if progress:
            progress(f"propagation operator norm: step {ell + 1}/{flow.policy.N}")

        def forward(x, ell=ell):
            for k in range(ell + 1, flow.policy.N):
                x = flow.tangent(k, x)
            return settings.select(x)

        def backward(y, ell=ell):
            x = torch.zeros_like(initial)
            x[:, :settings.action_steps, :settings.action_dim] = y
            for k in range(flow.policy.N - 1, ell, -1):
                x = flow.adjoint(k, x)
            return x

        tau.append(power_iteration(forward, backward, initial, settings.power_iterations)
                   if ell < flow.policy.N - 1 else torch.ones_like(a[0]))
    return torch.stack(a), torch.stack(tau)


def first_order(policy, context, trajectory, dc):
    """delta_hat[k+1] = Jz[k] delta_hat[k] + Jc[k] Delta c."""
    d = torch.zeros_like(trajectory[0])
    states = [d]
    for k in range(policy.N):
        d = d + policy.dt * policy.velocity_jvp(context, trajectory[k], d, k, dc)[1]
        states.append(d)
    return torch.stack(states)


def tube_curvature(policy, context, trajectory, predicted, dc, a, settings, progress=None):
    """Eqs. 36–37: center, radial pair, and fixed random boundary directions.

    All candidates satisfy ||d - delta_hat|| <= r. The grid maximum can still
    underestimate the continuous supremum, so the propagated radii are estimates.
    """
    gen = torch.Generator(device=trajectory.device).manual_seed(settings.direction_seed)
    fixed = [unit(torch.randn(trajectory[0, :1].shape, device=trajectory.device,
                              dtype=trajectory.dtype, generator=gen)) for _ in range(settings.directions - 2)]
    radius = torch.zeros_like(a[0])
    radii, curvature = [radius], []
    for k in range(policy.N):
        center = predicted[k]
        rr = radius.to(center.dtype).view(-1, 1, 1)
        candidates = [center]
        if radius.max() > 0:
            candidates += [center + rr * unit(center), center - rr * unit(center)]
            candidates += [center + rr * u for u in fixed]
        best = torch.zeros_like(radius)
        for d in candidates:
            for s in np.linspace(0, 1, settings.interpolation_points):
                tensors = tuple(t + s * v for t, v in zip(context.tensors, dc, strict=True))
                response = hessian_direction(
                    lambda q, ts, k=k: policy.velocity(context.with_tensors(ts), q, k),
                    (trajectory[k] + s * d, tensors), (d, dc))
                best = torch.maximum(best, row_norm(response))
        curvature.append(best)
        radius = a[k] * radius + abs(policy.dt) / 2 * best
        if not torch.isfinite(radius).all():
            raise FloatingPointError("The numerical curvature tube diverged; reduce the perturbation")
        radii.append(radius)
        if progress:
            progress(f"curvature: flow step {k + 1}/{policy.N}")
    return torch.stack(curvature), torch.stack(radii)


class CleanCache:
    """Clean trajectories and norms shared by one fixed-policy, fixed-context sweep.

    Only small trajectory/norm tensors are retained, never replicated VLM contexts.
    Create a new cache if model weights or context tensors are modified in place.
    """

    def __init__(self, policy, context, noise, settings):
        self.policy, self.context, self.settings = policy, context, settings
        self.noise = noise[:settings.first_order_draws].detach().clone()
        self.batches = {}

    def validate(self, policy, context, noise, settings):
        if (policy is not self.policy or context is not self.context or settings != self.settings
                or noise.dtype != self.noise.dtype or noise.device != self.noise.device
                or not torch.equal(noise[:settings.first_order_draws], self.noise)):
            raise ValueError("CleanCache requires the same policy, context, settings, and initial noise")

    @torch.no_grad()
    def batch(self, start, stop, progress=None):
        key = (start, stop)
        if key not in self.batches:
            c = self.context.replicate(stop - start)
            z = self.policy.sample(c, self.noise[start:stop])[0]
            a = tau = None
            if start < self.settings.curvature_draws:
                if progress:
                    progress(f"operator norms: draws {start + 1}–{stop}")
                a, tau = operator_norms(LinearizedFlow(self.policy, c, z), self.settings, progress)
            self.batches[key] = z, a, tau
        elif progress:
            progress(f"reusing clean trajectories and norms: draws {start + 1}–{stop}")
        return self.batches[key]


@torch.no_grad()
def estimate_bound(policy, context, dc, noise, settings=None, progress=None, *, clean_cache=None):
    """Return B, its two terms, translation m, residual budget b, and diagnostics.

    `context` and `dc` have batch size one; `noise` supplies at least
    first_order_draws fixed Gaussian samples. Output actions are normalized
    checkpoint coordinates selected by S, with no postprocessing/denormalization.
    Pass a CleanCache to reuse clean trajectories and norms across perturbations.
    """
    settings = Settings() if settings is None else settings
    if policy.N != settings.flow_steps:
        raise ValueError("Policy flow steps do not match the numerical settings")
    if len(noise) < settings.first_order_draws or context.batch != 1:
        raise ValueError("Need enough initial-noise draws and a batch-one context")
    if settings.action_steps > noise.shape[1] or settings.action_dim > noise.shape[2]:
        raise ValueError("Executed-action selection exceeds the model's output shape")
    if any(not torch.isfinite(t).all() for t in (noise, *dc)):
        raise ValueError("Noise and context displacement must be finite")
    clean_cache = CleanCache(policy, context, noise, settings) if clean_cache is None else clean_cache
    clean_cache.validate(policy, context, noise, settings)
    responses, ms, rs, gains, propagation = [], [], [], [], []
    with sdpa_kernel(SDPBackend.MATH):
        cuts = sorted({*range(0, settings.first_order_draws, settings.batch_size),
                       settings.curvature_draws, settings.first_order_draws})
        for start, stop in zip(cuts[:-1], cuts[1:], strict=True):
            c = context.replicate(stop - start)
            w = tuple(t.expand(stop - start, *t.shape[1:]) for t in dc)
            z, a, tau = clean_cache.batch(start, stop, progress)
            predicted = first_order(policy, c, z, w)
            responses.append(settings.select(predicted[-1]).flatten(1).cpu().numpy())
            if start < settings.curvature_draws:
                m, r = tube_curvature(policy, c, z, predicted, w, a, settings, progress)
                ms.append(m.cpu().numpy())
                rs.append(r.cpu().numpy())
                gains.append(a.cpu().numpy())
                propagation.append(tau.cpu().numpy())
            if progress:
                progress(f"bound: {stop}/{settings.first_order_draws} clean trajectories")
    response = np.concatenate(responses)
    curvature, radii, a, tau = [np.concatenate(parts, axis=1) for parts in (ms, rs, gains, propagation)]
    nonlinear_per_draw = abs(policy.dt) / 2 * np.sum(tau * curvature, axis=0)
    first, nonlinear = rms(response), rms(nonlinear_per_draw[:, None])
    translation = response.mean(axis=0)
    return dict(bound=first + nonlinear, first_order=first, nonlinear=nonlinear,
                translation=translation, residual_bound=rms(response - translation) + nonlinear,
                first_order_samples=response, curvature=curvature, radii=radii,
                state_norms=a, propagation_norms=tau)


@torch.no_grad()
def sample_actions(policy, context, noise, settings):
    """Draw final selected chunks without constructing any derivatives."""
    output = []
    with sdpa_kernel(SDPBackend.MATH):
        for start in range(0, len(noise), settings.batch_size):
            z = noise[start:start + settings.batch_size]
            c = context.replicate(len(z))
            for k in range(policy.N):
                z = policy.step(c, z, k)
            output.append(settings.select(z).flatten(1).cpu().numpy())
    return np.concatenate(output)
