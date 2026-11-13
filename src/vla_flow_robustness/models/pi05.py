"""pi0.5 as the paper uses it: an observation o, its context c = VLM(o), and the Euler sampler of the action expert.

Time convention. The checkpoint's velocity v runs in reversed time: the sampler starts at code time 1 (noise) and
steps by -1/N. The paper's field is u_{t_k}(z | c) = -v(z, 1 - t_k; c) with t_k = k / N, so the Euler step is
psi_k(z | c) = z + h u = z - v / N, with state Jacobian J^z_k = I - (1/N) dv/dz and context Jacobian
J^c_k = -(1/N) dv/dc at (z_k, c).
"""

from dataclasses import dataclass, replace

import torch
from lerobot.policies.common.vla_utils import make_att_2d_masks, prepare_attention_masks_4d
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from transformers.cache_utils import DynamicCache


@dataclass(frozen=True)
class Obs:
    """A preprocessed observation o: images in [-1, 1] (one [B, 3, 224, 224] tensor per slot), masks, tokens."""

    images: tuple
    img_masks: tuple
    tokens: torch.Tensor
    masks: torch.Tensor

    @property
    def cameras(self):
        """Image slots that hold a real camera (slot 0 agent view, slot 1 wrist; slot 2 is an empty pad)."""
        return [i for i, m in enumerate(self.img_masks) if bool(m[0])]

    def replicate(self, n):
        if n == 1:
            return self
        return replace(self, images=tuple(i.expand(n, *i.shape[1:]) for i in self.images),
                       img_masks=tuple(m.expand(n) for m in self.img_masks),
                       tokens=self.tokens.expand(n, -1), masks=self.masks.expand(n, -1))


@dataclass(frozen=True)
class Context:
    """c = VLM(o): the prefix keys and values the action expert attends to, for a fixed batch size."""

    kv: object
    pad: torch.Tensor

    @property
    def batch(self):
        return self.pad.shape[0]

    @property
    def tensors(self):
        """The keys and values as one flat tuple (K_1, V_1, ..., K_L, V_L), each [B, heads, seq, head_dim]."""
        return tuple(t for k, v, _ in self.kv for t in (k, v))

    def with_tensors(self, tensors):
        """This context's layout holding other keys and values, e.g. c + eps Delta c, or dual tensors under jvp.
        The cache iterates (keys, values, sliding window) per layer; the window slot is kept as is."""
        layers = [(tensors[2 * i], tensors[2 * i + 1], window) for i, (*_, window) in enumerate(self.kv)]
        return Context(DynamicCache(tuple(layers)), self.pad)

    def replicate(self, n):
        """Expand a batch-one prefix to n independent action draws."""
        if self.batch != 1 and self.batch != n:
            raise ValueError("Only a batch-one context can be replicated")
        ctx = self.with_tensors(tuple(t.expand(n, *t.shape[1:]) for t in self.tensors))
        return replace(ctx, pad=self.pad.expand(n, -1))

    def change(self, c_prime):
        """Delta c = c' - c in the layout of `tensors`."""
        if not torch.equal(self.pad, c_prime.pad):
            raise ValueError("Clean and perturbed prefix masks must match")
        keep = self.pad[:, None, :, None]
        return tuple((b - a) * keep for a, b in zip(self.tensors, c_prime.tensors, strict=True))


class Policy:
    def __init__(self, policy, preprocessor, postprocessor):
        self.policy = policy.eval()
        for p in policy.parameters():
            p.requires_grad_(False)
        self.preprocessor, self.postprocessor = preprocessor, postprocessor
        self.model = policy.model
        self.config = policy.config
        self.N = self.config.num_inference_steps
        self.dt = -1.0 / self.N

    @property
    def device(self):
        return next(self.policy.parameters()).device

    @torch.no_grad()
    def observe(self, batch):
        """Raw LeRobot batch -> o, through the policy's preprocessor and its own resize/pad/rescale path."""
        batch = self.preprocessor(batch)
        images, img_masks = self.policy._preprocess_images(batch)
        return Obs(tuple(images), tuple(img_masks), batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK])

    def context(self, obs):
        embs, pad, att = self.model.embed_prefix(list(obs.images), list(obs.img_masks), obs.tokens, obs.masks)
        att4 = prepare_attention_masks_4d(make_att_2d_masks(pad, att))
        pos = torch.cumsum(pad, dim=1) - 1
        pwe = self.model.paligemma_with_expert
        pwe.paligemma.model.language_model.config._attn_implementation = "eager"
        _, kv = pwe.forward(attention_mask=att4, position_ids=pos, past_key_values=None,
                            inputs_embeds=[embs, None], use_cache=True)
        return Context(kv, pad)

    def velocity(self, c, z, k):
        """The checkpoint's v at step k (code time 1 - k/N); u_{t_k}(z | c) = -v."""
        t = torch.full((z.shape[0],), 1.0 + k * self.dt, dtype=torch.float32, device=z.device)
        return self.model.denoise_step(prefix_pad_masks=c.pad, past_key_values=c.kv, x_t=z, timestep=t)

    def velocity_jvp(self, c, z, dz, k, dc=None):
        """(v, dv) at (z, c) by forward-mode autodiff, dv = dv/dz dz (+ dv/dc dc with a context tangent dc, in the
        layout of Context.tensors). One Euler step's linearization is then J^z_k dz + J^c_k dc = dz + dt dv."""
        with torch.enable_grad():
            if dc is None:
                return torch.func.jvp(lambda q: self.velocity(c, q, k), (z,), (dz,))
            return torch.func.jvp(lambda tensors, q: self.velocity(c.with_tensors(tensors), q, k), (c.tensors, z), (dc, dz))

    def step(self, c, z, k, v=None):
        """psi_k(z | c)."""
        return z + self.dt * (self.velocity(c, z, k) if v is None else v)

    def sample(self, c, z0):
        """z_0 .. z_N [N+1, B, chunk, 32] and v_0 .. v_{N-1} [N, B, chunk, 32]."""
        z, zs, vs = z0, [z0], []
        for k in range(self.N):
            v = self.velocity(c, z, k)
            z = self.step(c, z, k, v)
            zs.append(z)
            vs.append(v)
        return torch.stack(zs), torch.stack(vs)

    def noise(self, n, seed):
        """z_0 ~ N(0, I) of shape [n, chunk, 32] from a CUDA generator."""
        gen = torch.Generator(device=self.device).manual_seed(seed)
        shape = (n, self.config.chunk_size, self.config.max_action_dim)
        return torch.randn(shape, device=self.device, dtype=torch.float32, generator=gen)
