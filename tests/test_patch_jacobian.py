"""Patch blocks and directions of J^o (CPU), and J^o by reverse mode against forward mode and a central difference
for one draw (GPU, float32, about a minute)."""

import numpy as np
import pytest
import torch

from vla_flow_robustness.frame_analysis.patch_jacobian import patch_blocks, patch_directions
from vla_flow_robustness.perturbations.patch_direction import PATCH


def test_patch_blocks_index_mapping():
    jac = torch.zeros(2, 70, 2, 3, 224, 224)
    jac[1, 5, 1, 2, 31, 200] = 1.0
    blocks = patch_blocks(jac)
    assert blocks.shape == (2, 16, 16, 140, 3 * PATCH * PATCH)
    hit = blocks.nonzero().tolist()
    assert hit == [[1, 31 // PATCH, 200 // PATCH, 70 + 5, 2 * PATCH * PATCH + (31 % PATCH) * PATCH + 200 % PATCH]]


def test_patch_directions_match_numpy_svd():
    jac = torch.randn(3, 70, 2, 3, 28, 28, generator=torch.Generator().manual_seed(0))
    out = patch_directions(jac)
    block = patch_blocks(jac)[1, 0, 1].double().numpy()
    _, sigma, vt = np.linalg.svd(block, full_matrices=False)
    assert float(out["score"][1, 0, 1]) == pytest.approx(sigma[0] / np.sqrt(3), rel=1e-10)
    v = out["v"][1, 0, 1].flatten().numpy()
    assert abs(v @ vt[0]) == pytest.approx(1, abs=1e-10)
    assert v[np.abs(v).argmax()] > 0
    assert float(out["iso"][1, 0, 1]) == pytest.approx(np.sqrt((sigma**2).sum() / (3 * block.shape[1])), rel=1e-10)


@pytest.mark.gpu
@pytest.mark.sim
@pytest.mark.slow
def test_reverse_mode_matches_forward_mode_and_central_difference(checkpoint):
    from vla_flow_robustness.frame_analysis.frame import FrameScene, StudyFrame
    from vla_flow_robustness.frame_analysis.patch_jacobian import (
        central_difference,
        image_jacobian,
        jacobian_vector_product,
    )
    from vla_flow_robustness.models import exact_numerics, load_policy

    exact_numerics()
    policy = load_policy(checkpoint)
    scene = FrameScene(StudyFrame.load())
    o = policy.observe(scene.batch(scene.render()))
    scene.close()
    z0 = policy.noise(1, 3)
    jac = image_jacobian(policy, o, z0)[0].to(policy.device)

    gen = torch.Generator(device=z0.device).manual_seed(0)
    t = torch.randn(jac.shape[1:], device=z0.device, generator=gen)
    ref = jac.flatten(1) @ t.flatten()
    assert float((jacobian_vector_product(policy, o, z0, t) - ref).norm() / ref.norm()) < 1e-4

    patches = patch_directions(jac[None])
    cam, a, b = (int(i) for i in torch.unravel_index(patches["score"].argmax(), patches["score"].shape))
    t = torch.zeros_like(t)
    t[cam, :, a * PATCH:(a + 1) * PATCH, b * PATCH:(b + 1) * PATCH] = patches["v"][cam, a, b]
    ref = jac.flatten(1) @ t.flatten()
    assert float(ref.norm()) == pytest.approx(float(patches["score"][cam, a, b]), rel=1e-4)
    coarse, fine = (central_difference(policy, o, z0, t, eps) for eps in (0.02, 0.01))
    assert float(((4 * fine - coarse) / 3 - ref).norm() / ref.norm()) < 1e-3
