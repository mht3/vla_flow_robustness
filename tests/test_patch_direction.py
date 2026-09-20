import numpy as np
import pytest
import torch

from vla_flow_robustness.frame_analysis.clouds import image_change
from vla_flow_robustness.models.pi05 import Obs
from vla_flow_robustness.perturbations.patch_direction import (
    PATCH,
    apply_direction,
    load_directions,
    unclipped_norm,
)


@pytest.fixture
def o():
    gen = torch.Generator().manual_seed(0)
    images = tuple(torch.rand(1, 3, 224, 224, generator=gen) - 0.5 for _ in range(3))
    masks = (torch.tensor([True]), torch.tensor([True]), torch.tensor([False]))
    return Obs(images, masks, torch.zeros(1, 8, dtype=torch.long), torch.ones(1, 8, dtype=torch.bool))


@pytest.fixture
def direction():
    v = np.random.default_rng(0).standard_normal((3, PATCH, PATCH))
    return {"camera": 1, "row": 28, "col": 196, "v": (v / np.linalg.norm(v)).astype(np.float32)}


def test_only_the_chosen_patch_changes(o, direction):
    o_prime = apply_direction(o, direction, 0.3)
    for slot in (0, 2):
        assert torch.equal(o_prime.images[slot], o.images[slot])
    diff = (o_prime.images[1] - o.images[1])[0]
    r, c = direction["row"], direction["col"]
    assert torch.allclose(diff[:, r:r + PATCH, c:c + PATCH], torch.as_tensor(0.3 * direction["v"]), atol=1e-6)
    diff[:, r:r + PATCH, c:c + PATCH] = 0
    assert not diff.any()


def test_achieved_norm_is_the_requested_norm_until_clipping(o, direction):
    limit = unclipped_norm(o, direction)
    assert 0.5 < limit < 48
    for norm in (0.01, 0.3, 0.99 * limit):
        assert image_change(o, apply_direction(o, direction, norm)) == pytest.approx(norm, rel=1e-5)
    clipped = apply_direction(o, direction, 2 * limit)
    assert image_change(o, clipped) < 2 * limit
    assert clipped.images[1].abs().max() <= 1


def test_load_directions_round_trip(tmp_path, direction):
    other = {**direction, "camera": 0, "row": 0, "col": 14}
    np.savez(tmp_path / "d.npz", **{f"{w}_{k}": np.asarray(val) for w, d in (("worst", direction), ("random", other))
                                    for k, val in d.items()})
    loaded = load_directions(tmp_path / "d.npz")
    assert loaded["random"]["col"] == 14 and loaded["worst"]["camera"] == 1
    assert np.array_equal(loaded["worst"]["v"], direction["v"])
