"""The collector's direction-keeping record (B_propagated): which s it maxes over, what it scales by, and which runs it
refuses to pair with."""

import json

import numpy as np
import pytest

from vla_flow_robustness.scripts.collect_figure_data import propagated_rows, segment_record

S, N, DRAWS = 3, 2, 4


def prop():
    """Three segment points whose max over s differs per step and draw, so a max over the wrong axis shows."""
    executed = np.zeros((S, N + 1, DRAWS))
    executed[0, :, 0], executed[1, :, 1], executed[2, :, 2] = 1.0, 2.0, 3.0
    return {"s": np.array([0.0, 0.5, 1.0]), "M_VLM": np.array([0.1, 0.3, 0.2]),
            "M_VLM_max": np.array([0.1, 0.35, 0.2]), "executed": executed, "full": 2 * executed}


def base(draws=DRAWS):
    return {"constants": {"M_flow": 0.0, "M_VLM": 0.2}, "norms": {"a": np.ones((N, draws))}}


def test_segment_record_maxes_over_s_per_step_and_draw_and_scales_by_half_theta_squared():
    rec = segment_record(base(), prop(), du_norm=2.0)
    assert np.allclose(rec["ec_segment"], 2.0 * np.array([[1.0, 2.0, 3.0, 0.0]] * (N + 1)))   # (1/2) 2^2 = 2
    assert np.allclose(rec["ec_segment_full"], 2 * rec["ec_segment"])
    assert rec["constants"]["M_VLM"] == 0.35                   # raised to the largest ladder value on the segment


def test_the_clean_point_uses_s_0_alone_and_never_lowers_M_VLM():
    rec = segment_record(base(), prop(), du_norm=2.0, clean_point=True)
    assert np.allclose(rec["ec_segment"], 2.0 * np.array([[1.0, 0.0, 0.0, 0.0]] * (N + 1)))
    assert rec["constants"]["M_VLM"] == 0.2                    # 0.1 at s = 0 does not lower the record's 0.2


def test_segment_record_cuts_to_the_bound_draws_and_refuses_fewer_or_a_grid_without_s_0():
    assert segment_record(base(draws=2), prop(), 1.0)["ec_segment"].shape == (N + 1, 2)
    with pytest.raises(ValueError, match="draws"):
        segment_record(base(draws=8), prop(), 1.0)
    shifted = {**prop(), "s": np.array([0.25, 0.5, 1.0])}
    with pytest.raises(ValueError, match="s = 0"):
        segment_record(base(), shifted, 1.0)


def write(folder, **params):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run.json").write_text(json.dumps({k: str(v) for k, v in params.items()}))


@pytest.fixture
def runs(tmp_path):
    run, gap, path = tmp_path / "flow_steps", tmp_path / "gap", tmp_path / "vlm_propagated"
    write(run, checkpoint="ckpt", frame="f")
    write(gap, checkpoint="ckpt", frame="f", full="/full")
    write(path, checkpoint="ckpt", frame="f", full="/full")
    np.savez(path / "c1.npz", **prop())
    (path / "conditions.json").write_text(json.dumps({"c1": {"du_norm": 2.0}}))
    return run, gap, path


def test_a_matching_run_is_read(runs):
    run, gap, path = runs
    entry, arrays = propagated_rows(path, run, gap)["c1"]
    assert entry["du_norm"] == 2.0 and arrays["executed"].shape == (S, N + 1, DRAWS)
    assert propagated_rows(path.parent / "missing", run, gap) == {}


@pytest.mark.parametrize("params", [{"frame": "g"}, {"checkpoint": "other"}, {"full": "/other"}])
def test_a_run_of_another_frame_checkpoint_or_draw_set_is_refused(runs, params):
    run, gap, path = runs
    write(path, **{"checkpoint": "ckpt", "frame": "f", "full": "/full", **params})
    with pytest.raises(SystemExit):
        propagated_rows(path, run, gap)
