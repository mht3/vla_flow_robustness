"""The context-change norms on a synthetic cache: padding is ignored, Frobenius is the l2 norm of the vectorized
change, and the operator norm is the largest per-layer spectral norm over [tokens, heads * head_dim]."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vla_flow_robustness.frame_analysis.context import context_change, layers
from vla_flow_robustness.robustness_bound.flow_deviation import context_slack

B, HEADS, SEQ, VALID, DIM, L = 2, 2, 7, 5, 4, 3


def cache(kv, pad):
    return SimpleNamespace(kv=[(k, v, None) for k, v in kv], pad=pad)


def test_norms_of_a_known_change():
    gen = torch.Generator().manual_seed(0)

    def randn(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.float64)

    pad = torch.tensor([[1] * VALID + [0] * (SEQ - VALID)] * B, dtype=torch.bool)
    kv = [(randn(B, HEADS, SEQ, DIM), randn(B, HEADS, SEQ, DIM)) for _ in range(L)]
    delta = [[torch.zeros(B, HEADS, SEQ, DIM, dtype=torch.float64) for _ in range(2)] for _ in range(L)]
    u, w = randn(VALID), randn(HEADS, DIM)
    delta[1][1][:, :, :VALID] = torch.einsum("t,hd->htd", u, w)       # rank one across both heads of V_2
    spread = torch.eye(VALID, HEADS * DIM, dtype=torch.float64) * 0.6 * float(u.norm() * w.norm())
    delta[2][0][:, :, :VALID] = spread.reshape(VALID, HEADS, DIM).transpose(0, 1)   # K_3: larger fro, smaller op
    delta[2][0][:, :, VALID:] = 1e3                                                  # padded tokens are not part of c
    kv_prime = [tuple(t + d for t, d in zip(p, dp, strict=True)) for p, dp in zip(kv, delta, strict=True)]

    got = context_change(layers(cache(kv, pad)), layers(cache(kv_prime, pad)))

    size = float(u.norm() * w.norm())
    fro = (size ** 2 + VALID * (0.6 * size) ** 2) ** 0.5
    c_fro = sum(float((t[0, :, :VALID] ** 2).sum()) for p in kv for t in p) ** 0.5
    assert abs(got["fro"] - fro) < 1e-9 * fro
    assert abs(got["op"] - size) < 1e-9 * size
    assert abs(got["fro_rel"] - fro / c_fro) < 1e-12


# ------------------------------------------------------------------------------------------------------------
# The two forms of the theorem's backbone term T2 (flow_deviation.context_slack). They differ by which norm the
# VLM remainder e_c is charged on its way to the executed chunk, and that difference is what decides whether the
# bound is near the measurement or three orders above it, so the dispatch must be explicit and never implicit.
# ------------------------------------------------------------------------------------------------------------

N_STEPS, DRAWS = 3, 2


def slack_record(**extra):
    return {"du_norm": 2.0, "dc_hat_norm": 10.0, "h": 0.5, "constants": {"M_flow": 0.0, "M_VLM": 0.4},
            "forcing_norm": np.ones((N_STEPS, DRAWS)), "first_order_norm": np.ones((N_STEPS + 1, DRAWS)),
            "norms": {"a": np.full((N_STEPS, DRAWS), 1.5), "b": np.full((N_STEPS, DRAWS), 0.3),
                      "tau": np.ones((N_STEPS, DRAWS)), "sigma": np.array([0.7, 0.7])},
            "step_norms": {"tau": np.ones((N_STEPS, N_STEPS, DRAWS)),
                           "sigma": np.full((N_STEPS, DRAWS), 0.7)},
            **extra}


def test_operator_form_is_the_default_and_the_directional_form_is_opt_in():
    eps_c = 0.4 / 2 * 2.0**2                                  # (M_VLM / 2) ||Delta o||^2
    plain = slack_record()
    assert context_slack(plain) == pytest.approx(eps_c * 0.7)          # eq. 41 as printed
    assert context_slack(plain, form="directional") is None            # no run_context_direction for this record

    # ec_propagated is ||sum_l S T_{N,l+1} J^c_l e_c-hat|| per flow step and draw, already scaled to the size
    prop = np.array([[0.0, 0.0], [1.0, 3.0], [2.0, 4.0], [5.0, 5.0]])
    rec = slack_record(ec_propagated=prop)
    assert context_slack(rec) == pytest.approx(eps_c * 0.7)            # the default does NOT switch silently
    assert context_slack(rec, form="directional") == pytest.approx(5.0)
    assert context_slack(rec, 2, form="directional") == pytest.approx(np.sqrt((4 + 16) / 2))
    assert context_slack(rec, 0, form="directional") == 0.0
    with pytest.raises(ValueError, match="form"):
        context_slack(rec, form="tightest")


def test_the_operator_form_charges_the_worst_context_direction_and_the_directional_one_does_not():
    """On this frame the two differ by ~1700x; here only the mechanism is checked: sigma multiplies the
    remainder's NORM, so scaling sigma scales the operator form and leaves the directional one alone."""
    prop = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [4.0, 4.0]])
    rec = slack_record(ec_propagated=prop)
    louder = slack_record(ec_propagated=prop)
    louder["norms"] = {**louder["norms"], "sigma": louder["norms"]["sigma"] * 100}
    assert context_slack(louder) == pytest.approx(100 * context_slack(rec))
    assert context_slack(louder, form="directional") == context_slack(rec, form="directional") == 4.0
