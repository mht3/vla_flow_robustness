"""The a priori envelope and the two slack terms of the bound on toy records (flow_deviation, paper draft 15)."""

import numpy as np
import pytest

from vla_flow_robustness.robustness_bound.flow_deviation import (
    CONSTANTS,
    context_slack,
    envelope,
    flow_slack,
    per_step_draw,
    step_operators,
)

N, D = 3, 2


def record(M):
    a, b = np.full((N, D), 1.5), np.full((N, D), 0.3)
    tau = np.array([[2.0, 2.0], [1.5, 1.5], [1.0, 1.0]])
    return {"du_norm": 2.0, "dc_hat_norm": 10.0, "h": 0.5, "constants": M,
            "forcing_norm": np.array([[1, 2], [1, 2], [1, 2]], dtype=float),          # ||J^c_k J_VLM Delta o||
            "first_order_norm": np.array([[0, 0], [1, 2], [2, 4], [3, 6]], dtype=float),   # ||delta_hat_k||
            "norms": {"a": a, "b": b, "tau": tau, "sigma": np.array([0.7, 0.7])}}


def curve_of(M_flow, rho, h=0.5):
    """The eq. 40 / eq. 41 curvature term: ONE constant, no cross term (eq. 48 is a concatenation identity)."""
    return lambda rk: h / 2 * M_flow * (rk**2 + rho**2)


def test_zero_constants_give_zero_slack_and_the_refined_envelope_is_the_first_order_norm():
    rec = record(dict.fromkeys(CONSTANTS, 0.0))
    r, rho = envelope(rec)                                          # eq. 40, the headline
    assert rho == 10.0 and np.allclose(r[1:, 0], [1, 2.5, 4.75])    # r_{k+1} = 1.5 r_k + 1 at M = 0
    r, rho = envelope(rec, refined=True)
    assert np.allclose(r, rec["first_order_norm"])                  # the refinement carries row 0 exactly
    assert context_slack(rec) == 0 and flow_slack(rec) == 0 and flow_slack(rec, refined=True) == 0


def test_eq40_envelope_and_both_slacks_by_hand():
    rec = record({"M_flow": 2.0, "M_VLM": 0.4})
    eps_c = 0.4 / 2 * 2.0**2                                   # (M_VLM / 2) ||Delta o||^2
    rho = 10.0 + eps_c                                         # eq. 39
    r, got_rho = envelope(rec)
    assert got_rho == rho and r.shape == (N + 1, D)
    curve = curve_of(2.0, rho)
    rk = 0.0
    for k in range(N):                                         # eq. 40 as the paper prints it
        assert r[k, 0] == pytest.approx(rk)
        rk = 1.5 * rk + rec["forcing_norm"][k, 0] + 0.3 * eps_c + curve(rk)
    assert r[N, 0] == pytest.approx(rk)
    assert context_slack(rec) == pytest.approx(eps_c * 0.7)    # eq. 41, second term
    tau = rec["norms"]["tau"]
    per_draw = [sum(tau[ell, i] * curve(r[ell, i]) for ell in range(N)) for i in range(D)]
    assert flow_slack(rec) == pytest.approx(np.sqrt(np.mean(np.square(per_draw))))   # eq. 41, third term
    assert context_slack(rec, 0) == 0 and flow_slack(rec, 0) == 0


def test_refined_envelope_carries_the_first_order_norm_and_is_never_above_eq40():
    rec = record({"M_flow": 2.0, "M_VLM": 0.4})
    eps_c, rho = 0.8, 10.8
    r, _ = envelope(rec, refined=True)
    curve = curve_of(2.0, rho)
    qk = 0.0
    for k in range(N):
        rk = rec["first_order_norm"][k, 0] + qk
        assert r[k, 0] == pytest.approx(rk)
        qk = 1.5 * qk + 0.3 * eps_c + curve(rk)
    assert r[N, 0] == pytest.approx(rec["first_order_norm"][N, 0] + qk)
    # with ||delta_hat_k|| <= the forcing accumulated through ||J^z|| (as here), the refinement is never above eq. 40
    assert np.all(r <= envelope(rec)[0] + 1e-12)
    assert flow_slack(rec, refined=True) <= flow_slack(rec)


def test_no_cross_term_between_the_state_and_context_magnitudes():
    """Draft 14 charged 2 M_zc r rho; eq. 48 is Pythagorean, so eq. 40 charges only M (r^2 + rho^2)."""
    rec = record({"M_flow": 1.0, "M_VLM": 0.0})
    r, rho = envelope(rec)
    assert rho == 10.0
    rk = 0.0
    for k in range(N):
        assert r[k, 0] == pytest.approx(rk)
        rk = 1.5 * rk + rec["forcing_norm"][k, 0] + 0.5 / 2 * 1.0 * (rk**2 + 100.0)
    assert r[N, 0] == pytest.approx(rk)


def test_per_step_and_per_draw_constants_are_used_at_their_own_index():
    M = {"M_flow": np.array([[1.0, 100.0]] * N), "M_VLM": 0.0}
    r, _ = envelope(record(M))
    assert r[2, 1] > 20 * r[2, 0]                              # the per-draw constant only inflates its own draw
    M = {"M_flow": np.array([0.0, 1.0, 0.0]), "M_VLM": 0.0}    # a per-step vector: only step 1 contributes
    rec = record(M)
    r, _ = envelope(rec)
    base, _ = envelope(record({"M_flow": 0.0, "M_VLM": 0.0}))
    assert r[1, 0] == pytest.approx(base[1, 0])
    assert r[2, 0] - base[2, 0] == pytest.approx(0.5 / 2 * 1.0 * (base[1, 0] ** 2 + 10.0**2))


def test_missing_inputs_mean_no_slack():
    rec = {**record(dict.fromkeys(CONSTANTS, 1.0)), "norms": None}
    assert context_slack(rec) == 0 and flow_slack(rec) == 0


# ---------------------------------------------------------------------------------------------------------------
# Index alignment of eq. 41's third term, and the two claims the envelope's docstring makes.
# ---------------------------------------------------------------------------------------------------------------


def step_record(M):
    """`record` plus the per-step operator norms of operator_norms.step_norms: step_norms["tau"][k - 1, l] is
    ||S T_{k,l+1}|| for l < k and 0 for l >= k, so the theorem at step k pairs tau[k - 1, l] with M_flow[l] and r_l.
    Every entry is distinct, so any transposition or off-by-one changes the answer."""
    rec = record(M)
    tau = np.zeros((N, N))
    for k in range(1, N + 1):
        for ell in range(k):
            tau[k - 1, ell] = 1.0 + 0.5 * k + 0.125 * ell          # distinct, and tau[N-1] != rec's endpoint tau
    tau[N - 1] = rec["norms"]["tau"][:, 0]                          # row N is the endpoint row, as the runner writes it
    rec["step_norms"] = {"tau": np.repeat(tau[:, :, None], D, 2),
                         "sigma": np.repeat(np.array([0.2, 0.45, 0.7])[:, None], D, 1)}
    return rec


def test_flow_slack_at_an_intermediate_step_pairs_tau_l_with_r_l_and_M_l():
    """eq. 41 at flow step k: (h/2) (E (sum_{l<k} ||S T_{k,l+1}|| M_l (r_l^2 + rho^2))^2)^(1/2).

    `step_operators` slices step_norms["tau"][k - 1, :k], and `flow_slack` multiplies it by curve[:k], whose entry l
    is M_flow[l] (r_l^2 + rho^2) with r_l of the SAME l. Nothing else in the suite exercises that slice, so an
    off-by-one or a transposed row would pass every other test."""
    rec = step_record({"M_flow": np.array([1.0, 2.0, 4.0]), "M_VLM": 0.4})
    r, rho = envelope(rec)
    h, tau = rec["h"], rec["step_norms"]["tau"]
    for k in (1, 2, 3):
        want = [sum(tau[k - 1, ell, i] * h / 2 * rec["constants"]["M_flow"][ell] * (r[ell, i] ** 2 + rho**2)
                    for ell in range(k)) for i in range(D)]
        assert flow_slack(rec, k) == pytest.approx(np.sqrt(np.mean(np.square(want))))
        if k > 1:                       # the off-by-one alternatives are genuinely different numbers
            shifted = [sum(tau[k - 1, ell, i] * h / 2 * rec["constants"]["M_flow"][ell] * (r[ell + 1, i] ** 2 + rho**2)
                           for ell in range(k)) for i in range(D)]
            assert not np.isclose(flow_slack(rec, k), np.sqrt(np.mean(np.square(shifted))))


def test_step_operators_take_the_endpoint_from_the_endpoint_norms_and_row_k_minus_1_otherwise():
    rec = step_record({"M_flow": 1.0, "M_VLM": 0.0})
    for k in (1, 2):
        tau, sigma = step_operators(rec, k)
        assert tau.shape == (k, D) and np.allclose(tau, rec["step_norms"]["tau"][k - 1, :k])
        assert np.allclose(sigma, rec["step_norms"]["sigma"][k - 1])
    for step in (None, N):              # the endpoint reads record["norms"], not record["step_norms"]
        tau, sigma = step_operators(rec, step)
        assert np.allclose(tau, rec["norms"]["tau"]) and np.allclose(sigma, rec["norms"]["sigma"])
    assert flow_slack(rec, N) == pytest.approx(flow_slack(rec))
    assert context_slack(rec, N) == pytest.approx(context_slack(rec))


def test_per_step_draw_broadcasts_a_scalar_and_a_per_step_vector_but_never_a_wrong_draw_count():
    M = {"scalar": 2.0, "per_step": np.array([1.0, 2.0, 3.0]), "full": np.arange(N * 4, dtype=float).reshape(N, 4)}
    assert np.allclose(per_step_draw(M, "scalar", N, 4), 2.0)
    assert np.allclose(per_step_draw(M, "per_step", N, 4), np.array([[1.0], [2.0], [3.0]]))
    assert np.allclose(per_step_draw(M, "full", N, 4), M["full"])
    # MORE draws than the envelope has: the first `draws` are taken, positionally. That is only correct because
    # every run draws z_0 from the same seeded stream in the same order; nothing here can check that, so pin the
    # semantics rather than let a future change make it silent.
    assert np.allclose(per_step_draw(M, "full", N, 2), M["full"][:, :2])
    # FEWER draws than the envelope has: must raise, not broadcast one draw's constant over all of them
    with pytest.raises(ValueError):
        per_step_draw(M, "full", N, 8)
    with pytest.raises(ValueError):
        per_step_draw({"wrong_steps": np.ones((N + 1, 4))}, "wrong_steps", N, 4)


def test_the_envelope_rejects_a_drive_with_fewer_draws_than_its_operator_norms():
    rec = record({"M_flow": 1.0, "M_VLM": 0.4})
    rec["forcing_norm"] = rec["forcing_norm"][:, :1]
    with pytest.raises(ValueError, match="draws"):
        envelope(rec)


def test_the_refined_envelope_is_below_eq40_only_while_the_state_norm_dominates_the_row():
    """`envelope`'s docstring claims the refinement is never above eq. 40's r_k. The induction behind that needs

        ||delta_hat_{k+1}|| <= ||J^z_k||_op ||delta_hat_k|| + ||J^c_k Delta c-hat||,

    i.e. record["norms"]["a"] must be a true upper bound on the state Jacobian's gain along row 0. On the shipped
    spatial_t0_step20 run it is not: `a` is a 10-step power iteration on the NEAR-IDENTITY J^z_k = I + h du/dz,
    whose singular values are clustered, and it comes out up to 3.7% BELOW the gain row 0 actually realises (see
    overnight/findings/agent1_theorem1_audit.md). Where that happens the refinement rises above eq. 40. Pin both
    sides so the claim is not read as unconditional."""
    ok = record({"M_flow": 0.0, "M_VLM": 0.4})                 # a_k ||dhat_k|| + g_k >= ||dhat_{k+1}||: 1.5*1+1 >= 2
    assert np.all(envelope(ok, refined=True)[0] <= envelope(ok)[0] + 1e-12)

    under = record({"M_flow": 0.0, "M_VLM": 0.4})              # row 0 gains 2.6x over step 1 while `a` says 1.5x,
    under["first_order_norm"] = np.array([[0, 0], [1, 2], [2.6, 5.2], [5, 10]], dtype=float)   # a 4% under-estimate
    r_ref, r_40 = envelope(under, refined=True)[0], envelope(under)[0]
    assert r_ref[2, 0] == pytest.approx(3.2) and r_40[2, 0] == pytest.approx(3.1)
    assert np.any(r_ref > r_40 + 1e-12)


# ---------------------------------------------------------------------------------------------------------------
# The direction-keeping forms (B_segment): the backbone remainder carried as a vector, never charged sigma or ||J^c||.
# ---------------------------------------------------------------------------------------------------------------


def segment_record(M):
    """`record` plus run_propagated_curvature's two inputs, already scaled by (1/2) ||Delta o||^2 and maxed over s."""
    rec = record(M)
    rec["ec_segment"] = np.array([[0, 0], [0.1, 0.2], [0.2, 0.4], [0.3, 0.6]])        # executed chunk, for T2
    rec["ec_segment_full"] = 2 * rec["ec_segment"]                                    # full state, for the envelope
    return rec


def test_directional_envelope_by_hand_charges_the_backbone_remainder_no_Jc_gain():
    rec = segment_record({"M_flow": 2.0, "M_VLM": 0.4})
    rho = 10.0 + 0.4 / 2 * 2.0**2                              # rho_c keeps eps_c: it bounds ||Delta c|| itself
    r, got_rho = envelope(rec, segment=True)
    assert got_rho == rho
    curve = curve_of(2.0, rho)
    qk = 0.0
    for k in range(N):
        rk = rec["first_order_norm"][k, 0] + rec["ec_segment_full"][k, 0] + qk
        assert r[k, 0] == pytest.approx(rk)
        qk = 1.5 * qk + curve(rk)                              # no 0.3 * eps_c term: the ||J^c_k|| charge is gone
    assert r[N, 0] == pytest.approx(rec["first_order_norm"][N, 0] + rec["ec_segment_full"][N, 0] + qk)
    tau = rec["norms"]["tau"]
    per_draw = [sum(tau[ell, i] * curve(r[ell, i]) for ell in range(N)) for i in range(D)]
    assert flow_slack(rec, segment=True) == pytest.approx(np.sqrt(np.mean(np.square(per_draw))))


def test_segment_T2_is_the_rms_of_its_record_and_is_absent_without_it():
    rec = segment_record({"M_flow": 0.0, "M_VLM": 0.4})
    assert context_slack(rec, form="segment") == pytest.approx(np.sqrt(np.mean(rec["ec_segment"][N] ** 2)))
    assert context_slack(rec, 2, form="segment") == pytest.approx(np.sqrt(np.mean(rec["ec_segment"][2] ** 2)))
    assert context_slack(rec, 0, form="segment") == 0
    bare = record({"M_flow": 1.0, "M_VLM": 0.4})
    assert context_slack(bare, form="segment") is None
    assert flow_slack(bare, segment=True) == 0             # no ec_segment_full: no directional envelope
