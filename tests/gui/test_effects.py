"""A condition set in the GUI must feed the policy exactly what the paper's sweeps fed it."""

import numpy as np
import pytest

from vla_flow_robustness.gui.analysis.camera import camera_angles, camera_quat
from vla_flow_robustness.gui.analysis.perturb import ImageEffects
from vla_flow_robustness.perturbations import IMAGE_KEYS, apply, quat_about_local_axis


@pytest.fixture
def pixels():
    rng = np.random.default_rng(0)
    return {k: rng.integers(0, 256, (32, 32, 3), dtype=np.uint8) for k in IMAGE_KEYS}


@pytest.mark.parametrize("op,value,images", [("brightness", 1.2, (0, 1)), ("noise", 0.1, (1,))])
def test_one_effect_equals_the_paper_operator(pixels, op, value, images):
    effects = ImageEffects(**{op: value}, images=images)
    expected = apply(pixels, op, value, images=images)
    for key in IMAGE_KEYS:
        assert np.array_equal(effects.apply(pixels[key], camera_key=key), expected[key])


def test_patch_mask_confines_the_effect(pixels):
    effects = ImageEffects(brightness=1.5, regions={"image": ((0, 8, 4, 20),)})
    out = effects.apply(pixels["image"], camera_key="image")
    inside = np.zeros((32, 32), bool)
    inside[0:8, 4:20] = True
    assert np.array_equal(out[inside], apply(pixels, "brightness", 1.5)["image"][inside])
    assert np.array_equal(out[~inside], pixels["image"][~inside])
    assert np.array_equal(effects.apply(pixels["image2"], camera_key="image2"), pixels["image2"])


def test_camera_sliders_are_the_paper_rotation_and_round_trip():
    base = quat_about_local_axis([0.6, 0.2, -0.3, 0.7], "roll", 30)
    assert np.array_equal(camera_quat(base, 1.5, 0.0, 0.0), quat_about_local_axis(base, "yaw", 1.5))
    for angles in [(5.0, 0.0, 0.0), (-12.5, 7.0, 3.0), (0.01, -19.0, 18.0)]:
        np.testing.assert_allclose(camera_angles(base, camera_quat(base, *angles)), angles, atol=1e-9)
