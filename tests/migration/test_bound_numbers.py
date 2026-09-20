"""Migration checks: the new robustness_bound code reproduces the scratch repo's numbers from its stored runs.

Delete this folder once the migrated data is confirmed.
"""

import json

import numpy as np
import pytest

from vla_flow_robustness.robustness_bound.flow_deviation import bound, forcing, step_statistics
from vla_flow_robustness.robustness_bound.geometry import common_translation, field_change
from vla_flow_robustness.robustness_bound.transport import executed, paired_rms, w2

FLOW_STEP_PICKS = [("w2_steps_fig1ops", "brightness_u8_0.4"), ("w2_steps_fig1ops", "brightness_u8_2"),
                   ("w2_steps_fig1ops", "noise_u8_0.05"), ("w2_steps_fig1ops", "noise_u8_0.4"),
                   ("w2_steps_v1", "wrist_yaw_0.2"), ("w2_steps_large", "wrist_yaw_2")]


def final_executed(results, run, name):
    return executed(np.load(results / run / "clouds" / f"{name}.npz")["states"][-1])


@pytest.fixture(scope="module")
def dose(results):
    return json.loads((results / "dose_v3" / "dose_response_full.json").read_text())


def test_dose_response_numbers(results, dose):
    s0, s1 = final_executed(results, "dose_v3", "clean_s0"), final_executed(results, "dose_v3", "clean_s1")
    assert w2(s0, s1) == dose["floor_unpaired"]
    R = float(np.sqrt(((s0 - s0.mean(0)) ** 2).sum(1).mean()))
    assert R == pytest.approx(dose["R_exec"], rel=1e-6)
    for family in dose["families"].values():
        for row in family["rows"]:
            a_prime = final_executed(results, "dose_v3", row["id"])
            assert w2(s0, a_prime) == row["w2_same_draws"], row["id"]
            assert paired_rms(s0, a_prime) == pytest.approx(row["paired_C"], rel=1e-6, abs=1e-9), row["id"]


def test_paper_dose_values(dose):
    rows = {r["id"]: r for f in dose["families"].values() for r in f["rows"]}
    assert rows["aug_brightness_both_+3"]["w2_same_draws"] == pytest.approx(2.129511, abs=1e-6)
    assert rows["aug_noise_both_+0.1"]["w2_same_draws"] == pytest.approx(1.482184, abs=1e-6)
    assert rows["cam_wrist_yaw_+2"]["w2_same_draws"] == pytest.approx(4.153048, abs=1e-6)
    assert rows["aug_brightness_both_+1.05"]["du_norm"] == pytest.approx(21.00, abs=0.005)


@pytest.mark.slow
@pytest.mark.parametrize("run,cid", FLOW_STEP_PICKS)
def test_flow_step_statistics(results, run, cid):
    meta = json.loads((results / run / "meta.json").read_text())
    summary = json.loads((results / run / "summary.json").read_text())["conditions"][cid]
    clean, pert = np.load(results / run / "clean.npz"), np.load(results / run / f"{cid}.npz")
    N = clean["v"].shape[0]
    Pi = lambda x: executed(x)                                          # noqa: E731
    delta = Pi(pert["y"]) - Pi(clean["x"])
    delta_hat = Pi(pert["z"])
    phi = Pi(forcing(clean["v"], pert["v_prime"], -1.0 / N))           # code clock: h u = -v / N
    steps = step_statistics(delta, delta_hat, phi)
    for new, old in zip(steps, summary["steps"], strict=True):
        assert new["true"] == pytest.approx(old["S_exec"], rel=1e-9, abs=1e-12)
        assert new["first_order"] == pytest.approx(old["Z_exec"], rel=1e-9, abs=1e-12)
        assert new["residual"] == pytest.approx(old["resid_exec"], rel=1e-9, abs=1e-12)
        if "forcing" in new:
            assert new["forcing"] == pytest.approx(old["pair_force_exec"], rel=1e-9, abs=1e-12)
    w2_N = w2(Pi(clean["x"][-1]), Pi(pert["y"][-1]))
    assert w2_N == pytest.approx(meta["conditions"][cid]["w2_exec"][-1], rel=1e-12)
    b = bound(delta_hat[-1], delta[-1], w2_N)
    assert b["rho"] == pytest.approx(summary["endpoint"]["exec"]["bound_over_w2"], rel=1e-9)


@pytest.mark.parametrize("family", ["brightness", "wrist"])
def test_cloud_geometry_numbers(results, family):
    stored = json.loads((results.parents[1] / "paper/iclr_bound_figures/data" / f"cloud_geometry_{family}.json")
                        .read_text())
    clean = final_executed(results, "dose_v3", "clean_s0")
    for cid, old in stored["conditions"].items():
        a_prime = final_executed(results, "dose_v3", cid)
        disp, share = common_translation(clean, a_prime)
        assert disp == pytest.approx(old["exec70"]["disp_rms"], rel=1e-5)
        assert share == pytest.approx(old["exec70"]["translation_fraction"], rel=1e-5)
        d = a_prime - clean
        assert np.median(np.linalg.norm(d - d.mean(0), axis=1)) == pytest.approx(old["residual_median_full"], rel=1e-5)


def test_flow_field_numbers(results):
    stored = json.loads((results.parents[1] / "paper/iclr_bound_figures/data/flow_fields.json").read_text())
    fields = results / "shift_sweep_v2" / "fields"
    v = np.load(fields / "plane_exec_clean.npz")["v"].astype(np.float32)
    clean = executed(np.load(results / "shift_sweep_v2/clouds/clean_s0.npz")["states"][-1])
    R = next(r for r in json.loads((results / "shift_sweep_v2/metrics.json").read_text())
             if r["id"] == "null" and r["space"] == "exec")["radius_final_clean"]
    for cid, old in stored.items():
        v_prime = np.load(fields / f"plane_exec_{cid}.npz")["v"].astype(np.float32)
        _, rel_rms = field_change(v, v_prime)
        assert np.allclose(rel_rms, old["rel_rms_by_step"], rtol=1e-5)
        a_prime = executed(np.load(results / f"shift_sweep_v2/clouds/{cid}.npz")["states"][-1])
        assert np.linalg.norm((a_prime - clean).mean(0)) / R == pytest.approx(old["centroid_shift_R"], rel=1e-5)
