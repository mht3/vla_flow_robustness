"""The a priori envelope and the two slack terms of the bound on toy records (flow_deviation)."""

import numpy as np
import pytest

from vla_flow_robustness.robustness_bound.flow_deviation import (
    CONSTANTS,
    context_slack,
    curvature_ratios,
    envelope,
    flow_slack,
    violations,
)

N, D = 3, 2


def record(M):
    a, b = np.full((N, D), 1.5), np.full((N, D), 0.3)
    tau = np.array([[2.0, 2.0], [1.5, 1.5], [1.0, 1.0]])
    return {"du_norm": 2.0, "dc_hat_norm": 10.0, "h": 0.5, "constants": M,
            "forcing_norm": np.array([[1, 2], [1, 2], [1, 2]], dtype=float),          # ||J^c_k J_VLM Delta o||
            "first_order_norm": np.array([[0, 0], [1, 2], [2, 4], [3, 6]], dtype=float),   # ||delta_hat_k||
            "norms": {"a": a, "b": b, "tau": tau, "sigma": np.array([0.7, 0.7])}}


def test_zero_constants_give_zero_slack_and_the_refined_envelope_is_the_first_order_norm():
    rec = record({k: 0.0 for k in CONSTANTS})
    r, rho = envelope(rec, refined=False)
    assert rho == 10.0 and np.allclose(r[1:, 0], [1, 2.5, 4.75])          # r_{k+1} = 1.5 r_k + 1: eq. 46 at M = 0
    r, rho = envelope(rec)
    assert np.allclose(r, rec["first_order_norm"])                        # the refinement carries row 0 exactly
    assert context_slack(rec) == 0 and flow_slack(rec) == 0 and flow_slack(rec, refined=False) == 0


def test_paper_envelope_eq46_and_slacks_by_hand():
    M = {"M_zz": 2.0, "M_zc": 0.5, "M_cc": 0.1, "M_VLM": 0.4}
    rec = record(M)
    eps_c = 0.4 / 2 * 2.0**2                                   # (M_VLM / 2) ||Delta o||^2
    rho = 10.0 + eps_c                                         # eq. 44
    r, got_rho = envelope(rec, refined=False)
    assert got_rho == rho and r.shape == (N + 1, D)
    curve = lambda rk: 0.5 / 2 * (2.0 * rk**2 + 2 * 0.5 * rk * rho + 0.1 * rho**2)      # noqa: E731
    rk = 0.0
    for k in range(N):                                         # eq. 46
        assert r[k, 0] == pytest.approx(rk)
        rk = 1.5 * rk + rec["forcing_norm"][k, 0] + 0.3 * eps_c + curve(rk)
    assert r[N, 0] == pytest.approx(rk)
    assert context_slack(rec) == pytest.approx(eps_c * 0.7)   # eq. 47, second term
    tau = rec["norms"]["tau"]
    per_draw = [sum(tau[l, i] * curve(r[l, i]) for l in range(N)) for i in range(D)]
    assert flow_slack(rec, refined=False) == pytest.approx(np.sqrt(np.mean(np.square(per_draw))))   # third term
    assert context_slack(rec, 0) == 0 and flow_slack(rec, 0) == 0


def test_refined_envelope_carries_the_first_order_norm_and_is_never_above_eq46():
    M = {"M_zz": 2.0, "M_zc": 0.5, "M_cc": 0.1, "M_VLM": 0.4}
    rec = record(M)
    eps_c, rho = 0.8, 10.8
    r, _ = envelope(rec)
    curve = lambda rk: 0.5 / 2 * (2.0 * rk**2 + 2 * 0.5 * rk * rho + 0.1 * rho**2)      # noqa: E731
    qk = 0.0
    for k in range(N):
        rk = rec["first_order_norm"][k, 0] + qk
        assert r[k, 0] == pytest.approx(rk)
        qk = 1.5 * qk + 0.3 * eps_c + curve(rk)
    assert r[N, 0] == pytest.approx(rec["first_order_norm"][N, 0] + qk)
    # with ||delta_hat_k|| <= the forcing accumulated through ||J^z|| (as here), the refinement is never above eq. 46
    assert np.all(r <= envelope(rec, refined=False)[0] + 1e-12)
    assert flow_slack(rec) <= flow_slack(rec, refined=False)
    tau = rec["norms"]["tau"]
    per_draw = [sum(tau[l, i] * curve(r[l, i]) for l in range(N)) for i in range(D)]
    assert flow_slack(rec) == pytest.approx(np.sqrt(np.mean(np.square(per_draw))))


def test_per_step_and_per_draw_constants_are_used_at_their_own_index():
    M = {"M_zz": np.array([[1.0, 100.0]] * N), "M_zc": 0.0, "M_cc": 0.0, "M_VLM": 0.0}
    r, _ = envelope(record(M))
    assert r[2, 1] > 20 * r[2, 0]
    M = {"M_zz": 0.0, "M_zc": 0.0, "M_cc": np.array([0.0, 1.0, 0.0]), "M_VLM": 0.0}
    r, _ = envelope(record(M))
    first = record(M)["first_order_norm"]
    assert r[1, 0] == first[1, 0] and r[2, 0] - first[2, 0] == pytest.approx(0.25 * 1.0 * 10.0**2)   # step 1 only


def test_missing_inputs_mean_no_slack():
    rec = {**record({k: 1.0 for k in CONSTANTS}), "norms": None}
    assert context_slack(rec) == 0 and flow_slack(rec) == 0


def test_curvature_ratios_and_violations():
    h = 0.5
    delta = np.zeros((N + 1, D, 4))
    delta[1:, :, 0] = 2.0                                     # ||delta_k|| = 2 for k >= 1
    e_zz = np.zeros((N, D, 4))
    e_zz[1:, :, 0] = 3.0                                      # 2 * 3 / (h * 4) = 3
    e_zc = np.zeros((N, D, 4))
    e_zc[1:, :, 1] = 1.0                                      # 1 / (h * 2 * 5) = 0.2
    e_cc = np.zeros((N, D, 4))
    e_cc[:, :, 2] = 0.25                                      # 2 * 0.25 / (h * 25) = 0.04
    got = curvature_ratios(e_zz, e_cc, e_zc, delta, 5.0, h)
    assert np.allclose(got["M_zz"][1:], 3.0) and np.isnan(got["M_zz"][0]).all()
    assert np.allclose(got["M_zc"][1:], 0.2) and np.allclose(got["M_cc"], 0.04)
    v = violations(got, {"M_zz": 2.5, "M_zc": np.full((N, D), 0.3), "M_cc": np.array([0.05, 0.03, 0.05])})
    assert v["M_zz"] == {"exceeded": 2 * D, "pairs": 2 * D, "max_excess": pytest.approx(1.2)}
    assert v["M_zc"]["exceeded"] == 0 and v["M_zc"]["pairs"] == 2 * D
    assert v["M_cc"]["exceeded"] == D and v["M_cc"]["pairs"] == N * D          # 0.04 / 0.03 is 33% over
    assert violations(got, {"M_zz": 2.8})["M_zz"]["exceeded"] == 0            # 7% over: within the tolerance
