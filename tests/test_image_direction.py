from dataclasses import dataclass

import pytest

torch = pytest.importorskip("torch")

from vla_flow_robustness.perturbations.image_direction import apply_image_direction, family_direction  # noqa: E402


@dataclass(frozen=True)
class FakeObs:
    images: tuple


def obs(seed, scale=0.5):
    g = torch.Generator().manual_seed(seed)
    return FakeObs(tuple(scale * torch.rand(1, 3, 4, 4, generator=g) for _ in range(3)))


def size(a, b):
    return float(torch.sqrt(sum(((y - x).double() ** 2).sum() for x, y in zip(a.images, b.images, strict=True))))


def test_family_direction_has_unit_norm_over_every_slot_and_skips_unchanged_ones():
    o = obs(0)
    o_ref = FakeObs((o.images[0] + 0.1, o.images[1] * 1.2, o.images[2]))          # the third slot does not change
    u = family_direction(o, o_ref)
    assert float(sum((d.double() ** 2).sum() for d in u)) == pytest.approx(1.0)
    assert not u[2].any()


def test_a_ray_reaches_sizes_no_eight_bit_change_can():
    """One 8-bit step of one pixel already has ||Delta o|| = 2 / 255; the ray goes three orders below it."""
    o = obs(1)
    u = family_direction(o, FakeObs(tuple(x * 1.1 for x in o.images)))
    for s in (1e-5, 0.01, 0.3):
        assert size(o, apply_image_direction(o, u, s)) == pytest.approx(s, rel=1e-3)


def test_a_ray_is_one_direction_at_every_size():
    o = obs(2)
    u = family_direction(o, FakeObs(tuple(x + 0.05 * torch.randn_like(x) for x in o.images)))
    small, large = (apply_image_direction(o, u, s) for s in (0.01, 0.2))
    a = torch.cat([(y - x).flatten() for x, y in zip(o.images, small.images, strict=True)])
    b = torch.cat([(y - x).flatten() for x, y in zip(o.images, large.images, strict=True)])
    assert float(torch.dot(a, b) / (a.norm() * b.norm())) == pytest.approx(1.0, abs=1e-5)


def test_the_clip_shortens_a_large_step_and_keeps_the_image_valid():
    o = obs(3, scale=0.9)
    u = family_direction(o, FakeObs(tuple(x * 1.1 for x in o.images)))
    far = apply_image_direction(o, u, 50.0)
    assert all(float(x.abs().max()) <= 1.0 for x in far.images)
    assert size(o, far) < 50.0


def test_a_reference_that_changes_nothing_is_refused():
    o = obs(4)
    with pytest.raises(ValueError):
        family_direction(o, o)
