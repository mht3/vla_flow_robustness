"""One paired measurement at the frame on screen (GPU), under the paper's protocol.

From observations o (clean) and o' (perturbed): the executed action clouds a = Pi(z_N | o) and a' = Pi(z_N | o') from
the same noise draws z_0 (seed 0, the paper's pairing), an independent clean cloud from seed 1 for the Baseline (the
paper's clean_s1), and both velocity fields on the clean executed chunk's PC1 x PC2 plane.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from ...frame_analysis.clouds import image_change, solve
from ...frame_analysis.fields import field_at
from ...robustness_bound.geometry import exec_plane_box
from ...robustness_bound.transport import ACTION_DIM, N_EXEC, executed

NOISE_SEED, BASELINE_SEED = 0, 1
BATCH = 32


@dataclass
class Measurement:
    label: str
    frame_note: str
    a: np.ndarray                   # [M, 70] executed actions under o
    a_prime: np.ndarray             # [M, 70] under o', same z_0 row for row
    a_baseline: np.ndarray | None   # [M, 70] under o, independent z_0: what an unpaired estimate sees
    plane: dict | None
    images: dict                    # "clean" / "perturbed": [cameras, 3, H, W] in [-1, 1]
    image_change: float             # ||o' - o|| over the camera inputs
    seconds: float


def _camera_images(o) -> np.ndarray:
    return np.stack([o.images[i][0].float().cpu().numpy() for i in o.cameras])


def _plane(policy, o, o_prime, z, z_prime, batch, progress) -> dict:
    basis, points = exec_plane_box(z.reshape(len(z), -1), [z_prime.reshape(len(z_prime), -1)])
    steps = [0, policy.N // 2, policy.N - 1]
    n = N_EXEC * ACTION_DIM

    def field(obs, tag):
        progress.check()
        progress.status(f"velocity field ({tag}): {len(points)} points")
        return field_at(policy, obs, points, batch, steps)

    return dict(
        a_axis=np.linspace(basis["lo"][0], basis["hi"][0], basis["na"]),
        b_axis=np.linspace(basis["lo"][1], basis["hi"][1], basis["nb"]),
        mu=basis["mu"][:n], axes=np.stack([basis["u1"][:n], basis["u2"][:n]]), steps=steps, N=policy.N,
        v=field(o, "clean"), v_prime=field(o_prime, "perturbed"),
    )


def measure(policy, o, o_prime, *, draws: int, plane: bool = True, baseline: bool = True, label: str = "",
            frame_note: str = "", progress, batch: int = BATCH) -> Measurement:
    started = perf_counter()

    def cloud(obs, seed, tag):
        progress.check()
        progress.status(f"{tag}: {draws} draws")
        return solve(policy, obs, policy.noise(draws, seed), batch)

    z = cloud(o, NOISE_SEED, "clean cloud")
    z_prime = cloud(o_prime, NOISE_SEED, "perturbed cloud")
    z_base = cloud(o, BASELINE_SEED, "independent clean cloud (Baseline)") if baseline else None
    plane_data = None
    if plane:
        try:
            plane_data = _plane(policy, o, o_prime, z, z_prime, batch, progress)
        finally:
            torch.cuda.empty_cache()
    return Measurement(
        label=label, frame_note=frame_note, a=executed(z), a_prime=executed(z_prime),
        a_baseline=None if z_base is None else executed(z_base), plane=plane_data,
        images={"clean": _camera_images(o), "perturbed": _camera_images(o_prime)},
        image_change=image_change(o, o_prime), seconds=perf_counter() - started,
    )
