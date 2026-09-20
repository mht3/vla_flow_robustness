import hashlib

import numpy as np
import pytest

from vla_flow_robustness.perturbations import IDENTITY, OPS, apply, quat_about_local_axis


@pytest.fixture
def pixels():
    rng = np.random.default_rng(0)
    return {k: rng.integers(0, 256, (32, 32, 3), dtype=np.uint8) for k in ("image", "image2")}


@pytest.mark.parametrize("op", OPS)
def test_identity_level_leaves_images_unchanged(pixels, op):
    out = apply(pixels, op, IDENTITY[op])
    for k in pixels:
        assert np.array_equal(out[k], pixels[k])


@pytest.mark.parametrize("op,value", [("brightness", 1.5), ("noise", 0.1), ("zoom", 1.5)])
def test_only_the_selected_image_changes(pixels, op, value):
    out = apply(pixels, op, value, images=(1,))
    assert np.array_equal(out["image"], pixels["image"])
    assert not np.array_equal(out["image2"], pixels["image2"])
    assert out["image2"].dtype == np.uint8 and out["image2"].shape == pixels["image2"].shape


@pytest.mark.parametrize("op,value,digest", [
    ("brightness", 1.5, "b9effbf8b738f963b2731191ec4510fefc5a23056fecaba7701c51d7412310f1"),
    ("noise", 0.1, "5a2c2005be99fef6383bd084c0fdf919b8c9ce93cb41ec16633bf42aeed77237"),
])
def test_paper_operator_bytes(pixels, op, value, digest):
    """The Figure 1 operators must not drift (e.g. a torchvision upgrade or a new noise seed)."""
    out = apply(pixels, op, value)
    assert hashlib.sha256(out["image"].tobytes() + out["image2"].tobytes()).hexdigest() == digest


def test_camera_yaw_turns_about_the_camera_axis():
    """From a camera rolled 90 degrees, a local yaw differs from a world-frame one (left multiplication)."""
    base = quat_about_local_axis([1, 0, 0, 0], "roll", 90)
    assert np.allclose(quat_about_local_axis(base, "yaw", 90), [0.5, -0.5, 0.5, 0.5])
