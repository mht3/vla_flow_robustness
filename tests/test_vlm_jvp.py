"""Delta c-hat = J_VLM Delta o on the policy: a Richardson central difference of the backbone along the tangent, and
the batch-1 tangent against the context the flow is solved at."""

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

pytestmark = [pytest.mark.gpu, pytest.mark.sim, pytest.mark.slow]
B = 4


def test_context_tangent_matches_central_difference_and_every_batch_row(checkpoint):
    from vla_flow_robustness.frame_analysis.apriori import context_tangent, image_tangent
    from vla_flow_robustness.frame_analysis.clouds import frame_context
    from vla_flow_robustness.frame_analysis.conditions import flow_step_condition
    from vla_flow_robustness.frame_analysis.frame import FrameScene, StudyFrame
    from vla_flow_robustness.models import exact_numerics, load_policy
    from vla_flow_robustness.perturbations.image_direction import apply_image_direction, family_direction

    exact_numerics()
    policy = load_policy(checkpoint)
    scene = FrameScene(StudyFrame.load())
    clean = scene.render()
    o = policy.observe(scene.batch(clean))
    o_ref = policy.observe(scene.batch(scene.perturbed(clean, flow_step_condition("brightness", 0.1))))
    scene.close()
    u = family_direction(o, o_ref)
    dc_hat = context_tangent(policy, o, tuple(u[slot] for slot in o.cameras))

    def context_at(eps):
        return policy.context(apply_image_direction(o, u, eps)).tensors

    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        central = [[(a - b) / (2 * eps) for a, b in zip(context_at(eps), context_at(-eps), strict=True)]
                   for eps in (1.0, 0.5)]
        richardson = [(4 * fine - coarse) / 3 for coarse, fine in zip(*central, strict=True)]
        # on the valid prefix tokens only, the ones frame_analysis/context.layers keeps: the action expert masks the
        # padded prompt tokens, where the two derivatives differ and neither reaches the flow
        keep = policy.context(o).pad[0].bool()
        num = sum(((r - d)[..., keep, :] ** 2).sum() for r, d in zip(richardson, dc_hat, strict=True)) ** 0.5
        den = sum((d[..., keep, :] ** 2).sum() for d in dc_hat) ** 0.5
        # small steps: e_c is ~1% of Delta c at eps = 1 and the clip to [-1, 1] is idle there, while the float32
        # roundoff of VLM(o') (||e_c|| ~ 8e-3 at the controls) is ~2e-3 / eps of a central difference
        assert float(num / den) < 5e-3, float(num / den)

        # the context replicated to the flow's batch equals the batch-1 context on every row, so its tangent does
        c1, cB = policy.context(o), frame_context(policy, o, B)
        rows = max(float((full - one.expand_as(full)).abs().max() / one.abs().max())
                   for one, full in zip(c1.tensors, cB.tensors, strict=True))
        assert rows < 1e-4, rows
    small = context_tangent(policy, o, image_tangent(o, apply_image_direction(o, u, 0.5)))
    scale = max(float((s - 0.5 * d).abs().max() / (0.5 * d).abs().max()) for s, d in zip(small, dc_hat, strict=True))
    assert scale < 1e-3, scale         # o' - o in float32 carries the rounding the unit direction does not
