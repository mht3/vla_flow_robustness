"""Migration checks on the GPU (float32 runs): the new code reproduces the stored runs bit for bit."""

import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.gpu, pytest.mark.sim, pytest.mark.slow]
B = 16


@pytest.fixture(scope="module")
def float32_rig(checkpoint):
    from vla_flow_robustness.frame_analysis.frame import FrameScene, StudyFrame
    from vla_flow_robustness.models import exact_numerics, load_policy

    exact_numerics()
    policy = load_policy(checkpoint)
    scene = FrameScene(StudyFrame.load())
    clean = scene.render()
    yield policy, scene, clean, policy.observe(scene.batch(clean))
    scene.close()


def test_noise_stream(float32_rig, results):
    policy = float32_rig[0]
    stored = np.load(results / "bound2_v1" / "noise.npz")["s2"]
    assert np.array_equal(policy.noise(len(stored), 2).cpu().numpy(), stored)


def test_clean_trajectory(float32_rig, results):
    from vla_flow_robustness.frame_analysis.clouds import frame_context
    from vla_flow_robustness.frame_analysis.flow_steps import clean_trajectory

    policy, _, _, o = float32_rig
    stored = np.load(results / "w2_steps_fig1ops" / "clean.npz")
    z, v = clean_trajectory(policy, frame_context(policy, o, B), policy.noise(1024, 2)[:2 * B])
    assert np.array_equal(z.cpu().numpy(), stored["x"][:, :2 * B])
    assert np.array_equal(v.cpu().numpy(), stored["v"][:, :2 * B])


def test_flow_steps_first_batch(float32_rig, results):
    """Row 3 (exact forcing, state Jacobian under c') is the scratch repo's first-order trajectory, bit for bit."""
    from vla_flow_robustness.frame_analysis.clouds import frame_context
    from vla_flow_robustness.frame_analysis.conditions import flow_step_condition
    from vla_flow_robustness.frame_analysis.flow_steps import perturbed_run

    policy, scene, clean, o = float32_rig
    run = results / "w2_steps_fig1ops"
    stored_clean, stored = np.load(run / "clean.npz"), np.load(run / "brightness_u8_0.4.npz")
    o_prime = policy.observe(scene.batch(scene.perturbed(clean, flow_step_condition("brightness", 0.4))))
    z, v = (torch.as_tensor(stored_clean[k][:, :B], device=policy.device) for k in ("x", "v"))
    out = perturbed_run(policy, frame_context(policy, o, B), frame_context(policy, o_prime, B), z, v)
    for new, old in (("z_prime", "y"), ("v_prime", "v_prime"), ("delta_hat_3", "z")):
        assert np.array_equal(out[new], stored[old][:, :B, :, :7]), new
    assert np.array_equal(out["delta_hat_2"][1], out["delta_hat_3"][1])
