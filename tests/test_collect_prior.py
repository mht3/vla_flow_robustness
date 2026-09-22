"""The collector takes the a-priori row only from a run that provably perturbed the same image on the same draws."""

import json

import numpy as np
import pytest

from vla_flow_robustness.scripts.collect_figure_data import prior_row, prior_rows


def write_run(folder, clean, **params):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run.json").write_text(json.dumps({k: str(v) for k, v in {"clean": clean, **params}.items()}))


@pytest.fixture
def runs(tmp_path):
    run, apriori = tmp_path / "flow_steps", tmp_path / "apriori"
    write_run(run, "", n=4, checkpoint="ckpt", frame="f")
    write_run(apriori, run / "clean.npz", n=4, checkpoint="ckpt", frame="f")
    row = np.arange(11 * 4 * 50 * 7, dtype=np.float32).reshape(11, 4, 50, 7)
    np.savez(apriori / "c1.npz", delta_hat_prior=row)
    (apriori / "conditions.json").write_text(json.dumps({"c1": {"du_norm": 2.0, "dc_hat_fro": 5.0}}))
    return run, apriori


def test_a_matching_run_is_read(runs):
    run, apriori = runs
    row, dc, forcing = prior_row(apriori, prior_rows(apriori, run), {"du_norm": 2.0}, "c1", 4)
    assert row.shape == (11, 4, 70) and dc == 5.0 and forcing is None        # a run from before the forcing norms


def test_a_condition_the_run_does_not_hold_falls_back(runs):
    run, apriori = runs
    assert prior_row(apriori, prior_rows(apriori, run), {"du_norm": 2.0}, "other", 4) == (None, None, None)


def test_no_apriori_folder_means_no_rows(tmp_path):
    write_run(tmp_path / "flow_steps", "", n=4, checkpoint="ckpt", frame="f")
    assert prior_rows(tmp_path / "missing", tmp_path / "flow_steps") == {}


@pytest.mark.parametrize("params", [dict(n=8, checkpoint="ckpt", frame="f"), dict(n=4, checkpoint="other", frame="f"),
                                    dict(n=4, checkpoint="ckpt", frame="g")])
def test_a_run_on_other_draws_or_another_frame_is_refused(runs, params):
    run, apriori = runs
    write_run(apriori, run / "clean.npz", **params)
    with pytest.raises(SystemExit):
        prior_rows(apriori, run)


def test_a_run_on_another_clean_trajectory_is_refused(runs, tmp_path):
    run, apriori = runs
    write_run(apriori, tmp_path / "elsewhere" / "clean.npz", n=4, checkpoint="ckpt", frame="f")
    with pytest.raises(SystemExit):
        prior_rows(apriori, run)


def test_a_row_of_another_image_is_refused(runs):
    run, apriori = runs
    with pytest.raises(SystemExit):
        prior_row(apriori, prior_rows(apriori, run), {"du_norm": 2.1}, "c1", 4)
    with pytest.raises(SystemExit):
        prior_row(apriori, prior_rows(apriori, run), {"du_norm": 2.0, "directions_sha1": "abc"}, "c1", 4)
