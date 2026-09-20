"""The rows migration: row 3 of results/flow_steps is the previous run's delta_hat for all 512 draws (CPU).

Delete with the rest of tests/migration once results/flow_steps_prev is gone.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from vla_flow_robustness.robustness_bound.transport import executed

ROOT = Path(__file__).resolve().parents[2] / "results"


def previous_conditions():
    path = ROOT / "flow_steps_prev" / "conditions.json"
    return list(json.loads(path.read_text())) if path.exists() else []


@pytest.mark.parametrize("cid", previous_conditions())
def test_row_3_is_the_previous_first_order_trajectory(cid):
    new_path = ROOT / "flow_steps" / f"{cid}.npz"
    if not new_path.exists():
        pytest.skip(f"{new_path} not computed yet")
    new, old = np.load(new_path), np.load(ROOT / "flow_steps_prev" / f"{cid}.npz")
    assert np.array_equal(new["delta_hat_3"], old["delta_hat"])
    assert np.array_equal(new["z_prime"], old["z_prime"])
    assert np.array_equal(new["v_prime"], old["v_prime"])
    assert np.array_equal(new["delta_hat_2"][1], new["delta_hat_3"][1])


def test_row_1_first_step_is_near_the_exact_forcing_for_a_mild_perturbation():
    """delta_hat_1 at k = 1 is J^c_0 Delta c, the linearization of phi_0 = delta_hat_2 at k = 1 (brightness x1.4)."""
    path = ROOT / "flow_steps" / "brightness_0.4.npz"
    if not path.exists():
        pytest.skip(f"{path} not computed yet")
    run = np.load(path)
    d1, d2 = executed(run["delta_hat_1"][1]), executed(run["delta_hat_2"][1])
    assert np.linalg.norm(d1 - d2) < 0.2 * np.linalg.norm(d2)
